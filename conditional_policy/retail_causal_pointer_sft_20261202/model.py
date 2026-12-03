"""Causal portfolio decoder with shared stock pointers and count-conditioned frozen RVQ geometry."""
import math

import torch
from torch import nn
from torch.nn import functional as F


ASSETS = 11             # ten stocks, then cash
CONTEXT = 64


class SetBlock(nn.Module):
    """Shared attention across the 11 assets of one decision."""
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
                                nn.Dropout(dropout), nn.Linear(2 * width, width))

    def forward(self, assets):
        norm = self.norm(assets)
        attended = self.attention(norm, norm, norm, need_weights=False)[0]
        out = assets + attended
        return out + self.ff(out)


class HistoryRead(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.keys_values = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 3), nn.SiLU(),
                                nn.Dropout(dropout), nn.Linear(width * 3, width))
        self.register_buffer("slope", torch.tensor([.6, .16, .045, .012]))

    def forward(self, current, memory, age, allowed):
        def heads(v):
            return v.unflatten(-1, (4, -1)).transpose(1, 2)
        q = heads(self.query(current))
        k, v = (heads(x) for x in self.keys_values(memory).chunk(2, dim=-1))
        bias = (-age[None] * self.slope[:, None, None]).masked_fill(~allowed, -torch.inf)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        h = current + self.out(y.transpose(1, 2).flatten(-2))
        return h + self.ff(h)


class CausalAssetPointer(nn.Module):
    """One portfolio history position per time step; fields are conditional symbols inside it."""
    edit = False

    def __init__(self, codec=None, width=128, dropout=.1):
        super().__init__()
        if codec is None:
            from generate import CODEC as codec
        self.width = width
        self.register_buffer("pow12", 12 ** torch.arange(ASSETS))
        self.register_buffer("pow256", 256 ** torch.arange(4))
        stages = [0] + [int(codec.selection[n]["stages"]) for n in range(1, ASSETS+1)]
        self.register_buffer("stages", torch.tensor(stages))
        max_stages = max(stages)
        if max_stages > 8:
            raise ValueError("Packed two-word shape key supports at most eight bytes")
        self.max_stages = max_stages
        books = torch.zeros(ASSETS+1, max_stages, 256, ASSETS)
        scales = torch.ones(ASSETS+1, max_stages)
        square_root = torch.zeros(ASSETS+1, dtype=torch.bool)
        for n in range(2, ASSETS+1):
            book = torch.as_tensor(codec.books[n][:stages[n]], dtype=torch.float32)
            books[n,:stages[n],:,:n] = book
            scales[n,:stages[n]] = book.square().sum(-1).mean(-1).clamp_min(1.e-12)
            mode = codec.selection[n]["transform"]
            if mode not in ("sqrt","identity"):
                raise ValueError(mode)
            square_root[n] = mode == "sqrt"
        self.register_buffer("books", books)
        self.register_buffer("scale", scales)
        self.register_buffer("square_root", square_root)
        self.register_buffer("mem_rates", torch.tensor([1., .18, .04]))
        self.history_byte = nn.Embedding(256 * max_stages, 12)
        self.history_net = nn.Sequential(nn.Linear(ASSETS + max_stages*12 + 5, width),
                                        nn.LayerNorm(width), nn.SiLU(), nn.Linear(width,width))
        # For each candidate separately, preserve current/previous exposure and three summaries of its own history.
        self.asset_net = nn.Sequential(nn.Linear(59 + 5 + 9, width), nn.LayerNorm(width), nn.SiLU(),
                                       nn.Linear(width,width))
        self.exchange = nn.Sequential(SetBlock(width,dropout), SetBlock(width,dropout))
        self.account = nn.Sequential(nn.Linear(3*width+4,width), nn.LayerNorm(width), nn.SiLU(),
                                     nn.Linear(width,width))
        self.time = nn.ModuleList([HistoryRead(width,dropout), HistoryRead(width,dropout)])
        self.norm = nn.LayerNorm(width)
        self.condition = nn.Linear(width,2*width)
        self.asset_norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width,1)
        self.count = nn.Linear(width,ASSETS)
        self.member = nn.Linear(width,1)
        self.allocation = nn.Linear(width,1)
        self.size = nn.Embedding(ASSETS+1,width)
        self.steps = nn.Embedding(ASSETS,width)
        self.pointer_start = nn.Linear(width,width)
        self.pointer_query = nn.Linear(width,width)
        self.pointer_keys = nn.Linear(width,width)
        self.pointer_cell = nn.GRUCell(width,width)
        self.order_read = nn.Linear(width,width)
        self.order_hidden = nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width),nn.SiLU())
        self.gap = nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,1))
        self.shape_cell = nn.GRUCell(width,width)
        self.shape_step = nn.Embedding(max_stages,width)
        self.byte_embed = nn.Embedding(256*max_stages,width)
        self.residual_embed = nn.Linear(ASSETS,width)
        self.byte_output = nn.ModuleList(nn.Linear(width,256) for _ in range(max_stages))
        self.byte_prior = nn.Parameter(torch.zeros(ASSETS+1,max_stages,256))
        self.geometry = nn.Parameter(torch.zeros(ASSETS+1,max_stages))

    def fields(self, keys):
        order = keys[...,0,None] // self.pow12 % 12
        n = (order>0).sum(-1)
        bytes_ = torch.cat([keys[...,j,None] // self.pow256 % 256 for j in (1,2)],dim=-1)
        return order,n,bytes_[...,:self.max_stages]

    def token(self, action, key, weights):
        order,n,byte = self.fields(key)
        pos = torch.arange(ASSETS, device=key.device)
        rank = torch.zeros_like(weights).scatter_add(-1,(order-1).clamp_min(0),
                                                    (order>0).float()/(1+pos))
        # Sorting only historical weights makes the global memory independent of arbitrary stock slot IDs.
        sorted_w = weights.sort(descending=True,dim=-1).values
        stage = torch.arange(self.max_stages,device=key.device)
        emb = self.history_byte(byte + 256*stage)*(stage<self.stages[n,None])[...,None]
        flag = F.one_hot(action.long(),3).float()
        global_memory = self.history_net(torch.cat([sorted_w, weights[...,-1:], n[...,None]/ASSETS,
                                                    flag, emb.flatten(-2)],dim=-1))
        local = torch.stack([weights,(weights>0).float(),rank],dim=-1)
        return torch.cat([global_memory,local.flatten(-2)],dim=-1)

    def context(self,market,w,previous,mem,age,slot):
        b,t = w.shape[:2]
        allowed = (age>=0) & (age<CONTEXT)
        coeff = (-self.mem_rates[:,None,None]*age[None]).masked_fill(~allowed, -torch.inf).softmax(-1)
        local = mem[...,self.width:].reshape(b,-1,ASSETS,3)
        summaries = torch.einsum("rts,bsac->btarc",coeff.to(local.dtype),local).flatten(-2)
        market = F.pad(market,(0,0,0,1))
        cash = torch.zeros_like(w); cash[...,-1] = 1
        scalars = torch.stack([w,previous,w-previous,(w>0).float(),cash],dim=-1)
        assets = self.asset_net(torch.cat([market,scalars,summaries],dim=-1))
        assets = self.exchange(assets.flatten(0,1)).reshape(b,t,ASSETS,self.width)
        observations = torch.stack([w[...,-1],w.amax(-1),(w>0).sum(-1)/ASSETS,slot],dim=-1)
        h = self.account(torch.cat([assets.mean(2),assets.amax(2),(w[...,None]*assets).sum(2),observations],dim=-1))
        for block in self.time:
            h = block(h,mem[...,:self.width],age,allowed)
        h = self.norm(h)
        gain,bias = self.condition(h).chunk(2,dim=-1)
        e = self.asset_norm(assets*(1+gain.tanh()[:,:,None])+bias[:,:,None])
        return e,h

    def sequence(self,market,w,a,y,p):
        def shift(x):
            return torch.cat([torch.zeros_like(x[:,:1]),x[:,:-1]],dim=1)
        prev = shift(p)
        previous_action = torch.cat([torch.full_like(a[:,:1],2),a[:,:-1]],dim=1)
        mem = self.token(previous_action,shift(y),prev)
        steps = torch.arange(a.shape[1],device=w.device)
        return self.context(market,w,prev,mem,steps[:,None]-steps[None,:],(steps[None]/78).expand_as(a))

    def trigger(self,e,c):
        return self.gate(c).squeeze(-1)

    def auxiliary_logits(self,e,c):
        return self.member(e).squeeze(-1), self.allocation(e).squeeze(-1)

    def _generate(self,e,c,labels=None,weights=None,force_order=False):
        teacher = labels is not None and not force_order
        count_logits = self.count(c)
        if labels is None:
            n = count_logits.argmax(-1)+1
        else:
            gold_order,n,gold_bytes = self.fields(labels)
        mem_logits,weights_logits = self.auxiliary_logits(e,c)
        init = c + self.size(n)
        h = self.pointer_start(init).tanh()
        k = self.pointer_keys(e)
        used = torch.zeros_like(mem_logits,dtype=torch.bool)
        row = torch.arange(len(n),device=e.device)
        order = torch.zeros(len(n),ASSETS,device=e.device,dtype=torch.long)
        order_loss = c.new_zeros(len(c),dtype=torch.float32)
        summary = torch.zeros_like(h)
        maxn = int(n.max())
        for j in range(maxn):
            active = n>j
            q = self.pointer_query(h+self.steps.weight[j])
            logits = ((k*q[:,None]).sum(-1)/math.sqrt(self.width) + mem_logits).float()
            logits = logits.masked_fill(used,-1.e4)
            chosen = logits.argmax(-1) if labels is None else (gold_order[:,j]-1).clamp_min(0)
            if teacher:
                order_loss = order_loss + F.cross_entropy(logits,chosen,reduction="none")*active
            order[:,j] = (chosen+1)*active
            used = used | (F.one_hot(chosen,ASSETS).bool() & active[:,None])
            item = e[row,chosen] + self.steps.weight[j]
            next_h = self.pointer_cell(item,h)
            h = torch.where(active[:,None],next_h,h)
            summary = summary + self.order_read(item)*active[:,None]
        shape_h = self.order_hidden(torch.cat([h,init + summary/n[:,None].sqrt()],dim=-1))
        rank_features = e.gather(1,(order-1).clamp_min(0)[...,None].expand(-1,-1,self.width))
        positive = order>0
        # Positive successive gaps yield a sorted simplex, with one coordinate for each selected asset.
        gaps = F.softplus(self.gap(rank_features + self.steps.weight + shape_h[:,None]).squeeze(-1)).float()*positive
        mass = gaps.flip([-1]).cumsum(-1).flip([-1])
        mass = mass/mass.sum(-1,keepdim=True).clamp_min(1.e-8)
        base = torch.where(self.square_root[n,None],mass.clamp_min(1.e-12).sqrt()*positive,mass)
        residual = base
        qloss = c.new_zeros(len(c),dtype=torch.float32)
        stages = self.stages[n]
        bytes_ = torch.zeros(len(n),8,dtype=torch.long,device=c.device)
        prev = torch.zeros_like(shape_h)
        for j in range(int(stages.max())):
            active = stages>j
            bank = self.books[n,j]
            scale = self.scale[n,j].sqrt()[:,None]
            normalized = (residual/scale).clamp(-12,12)
            shape_h = self.shape_cell(prev + self.shape_step.weight[j] + self.residual_embed(normalized),shape_h)
            # Code 17 means different vectors at different counts and residual stages.
            # Drop the common ||residual||^2 term, then center the distance scores for stability.
            affinity = (2*(bank*residual[:,None]).sum(-1) - bank.square().sum(-1)) / self.scale[n,j,None]
            affinity = (affinity-affinity.amax(-1,keepdim=True)).clamp_min(-12.)
            logits = self.byte_output[j](shape_h).float() + self.byte_prior[n,j] + F.softplus(self.geometry[n,j,None])*affinity
            digit = gold_bytes[:,j] if teacher else logits.argmax(-1)
            if teacher:
                qloss = qloss + F.cross_entropy(logits,digit,reduction="none")*active
            bytes_[:,j] = digit*active
            prev = self.byte_embed(256*j+digit)
            residual = residual - bank[row,digit]
        if teacher:
            terms = dict(count=F.cross_entropy(count_logits.float(),n-1,reduction="none"),order=order_loss,
                         shape=qloss,size=n,stages=stages)
            if weights is not None:
                terms["membership"] = F.binary_cross_entropy_with_logits(mem_logits.float(),(weights>0).float(),reduction="none").mean(-1)
                terms["weight"] = .5*(weights_logits.float().softmax(-1)-weights).abs().sum(-1)
                sorted_gold = weights.gather(1,(order-1).clamp_min(0))*positive
                terms["ordered_weight"] = .5*(mass-sorted_gold).abs().sum(-1)
            return terms
        return torch.stack([(order*self.pow12).sum(-1),(bytes_[:,:4]*self.pow256).sum(-1),
                            (bytes_[:,4:]*self.pow256).sum(-1)],dim=-1)

    def teacher_terms(self,e,c,y,p):
        return self._generate(e,c,labels=y,weights=p)

    def predict_given_order(self,e,c,y):
        return self._generate(e,c,labels=y,force_order=True)

    def decode(self,e,c,y=None,weights=None,anchor=None):
        terms = self._generate(e,c,labels=y,weights=weights)
        return terms if y is None else (terms["count"]+terms["order"]+terms["shape"]).mean()

    def selection(self,e,c,anchor=None):
        gate = self.trigger(e,c)
        return gate,self.decode(e.flatten(0,1),c.flatten(0,1)).reshape(*gate.shape,3)

    def loss(self,market,w,a,y,p):
        e,c = self.sequence(market,w,a,y,p)
        gate = F.binary_cross_entropy_with_logits(self.trigger(e,c).float(),a.float())
        trade = a.bool()
        if not trade.any():
            return gate
        return gate + self.decode(e[trade],c[trade],y[trade],p[trade])


def build_model():
    return CausalAssetPointer()
