"""One portfolio per time position, a causal portfolio trunk and a conditional generative output head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from data import CODEC

WIDTH=96
CONTEXT=64

class HistoryBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(WIDTH,WIDTH);self.kv=nn.Linear(WIDTH,WIDTH*2)
        self.norm=nn.LayerNorm(WIDTH);self.out=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,192),nn.SiLU(),nn.Dropout(.12),nn.Linear(192,WIDTH))

    def forward(self,h,m,age):
        def heads(v):return v.reshape(v.size(0),v.size(1),4,WIDTH//4).transpose(1,2)
        q=heads(self.q(self.norm(h)));k,v=map(heads,self.kv(m).chunk(2,-1))
        rates=q.new_tensor([.6,.16,.045,.012])
        mask=(-rates[:,None,None]*age).masked_fill((age<0)|(age>=CONTEXT),float('-inf'))
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        h=h+self.out(z.transpose(1,2).reshape_as(h))
        return h+self.ff(h)

class PortfolioAR(nn.Module):
    def __init__(self,auxiliary=False,edit=False):
        super().__init__();self.auxiliary=auxiliary;self.edit=edit
        self.register_buffer('pow12',12**torch.arange(11));self.register_buffer('pow256',256**torch.arange(4))
        self.register_buffer('stages',torch.tensor([0]+[CODEC.selection[n]['stages'] for n in range(1,12)]))
        self.byte=nn.Embedding(256*6+1,12)
        self.history=nn.Sequential(nn.Linear(11*3+6*12+3,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.asset=nn.Sequential(nn.Linear(59+5,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,64))
        self.exchange=nn.MultiheadAttention(64,4,batch_first=True,dropout=.06)
        self.anorm=nn.LayerNorm(64)
        self.obs=nn.Sequential(nn.Linear(64*3+4,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.blocks=nn.ModuleList([HistoryBlock(),HistoryBlock()]);self.norm=nn.LayerNorm(WIDTH)
        self.gate=nn.Linear(WIDTH,1);self.count=nn.Linear(WIDTH,11)
        self.size=nn.Embedding(12,24);self.init=nn.Linear(WIDTH+24,64)
        self.step=nn.Embedding(11,64);self.ptr=nn.GRUCell(64,64);self.read=nn.Linear(64,64)
        self.start=nn.Parameter(torch.zeros(64));self.shape_init=nn.Linear(WIDTH+64+24,64)
        self.shape_start=nn.Parameter(torch.zeros(64));self.shape_rnn=nn.GRUCell(64,64)
        self.sbyte=nn.Embedding(6*256,64);self.shape_out=nn.ModuleList([nn.Linear(64,256) for _ in range(6)])
        self.member=nn.Linear(64+WIDTH,1);self.ratio=nn.Linear(64,1)
        if edit:
            self.keep_count=nn.Linear(WIDTH,1);self.keep_asset=nn.Linear(64,1);self.keep_weight=nn.Linear(64,1)

    def anchor_history(self,y):
        b,t=y.shape[:2];j=torch.arange(t,device=y.device)[None].expand(b,-1)
        idx=torch.where(y[:,:,0]>0,j,-1).cummax(1).values
        idx=torch.cat([torch.full_like(idx[:,:1],-1),idx[:,:-1]],1)
        valid=(idx>=0)&(j-idx<=CONTEXT)
        return y.gather(1,idx.clamp_min(0)[:,:,None].expand(-1,-1,3))*valid[:,:,None]

    @staticmethod
    def keep_field(logits,keep,ref,valid):
        # The only two operations are inheriting this field or emitting a categorical value.
        # No complete portfolio candidate is enumerated.
        p=keep.sigmoid()*valid[:,None]
        probs=logits.softmax(1)*(1-p)
        return probs.scatter_add(1,ref.clamp_min(0)[:,None],p).clamp_min(1e-30).log()

    def fields(self,y):
        seq=y[...,0,None]//self.pow12%12;n=(seq>0).sum(-1)
        q=torch.cat([y[...,i,None]//self.pow256%256 for i in (1,2)],-1)[...,:6]
        return seq,n,q

    def token(self,action,key,weights):
        seq,n,q=self.fields(key)
        idx=(seq-1).clamp_min(0)
        pos=torch.zeros_like(weights).scatter_add(-1,idx,(seq>0).to(weights.dtype)/(1+torch.arange(11,device=key.device)))
        stages=torch.arange(6,device=key.device)
        qemb=self.byte(q+256*stages)*(stages<self.stages[n,None])[...,None]
        flag=F.one_hot(action.long(),3).to(weights.dtype)
        return self.history(torch.cat([weights,(weights>0).float(),pos,qemb.flatten(-2),flag],-1))

    def context(self,market,w,previous,mem,age,slot):
        b,t=w.shape[:2];cash=torch.zeros_like(market[:,:,:1])
        m=torch.cat([market,cash],2);cf=torch.zeros_like(w);cf[:,:,-1]=1
        e=self.asset(torch.cat([m,torch.stack([w,previous,w-previous,(w>0).float(),cf],-1)],-1)).reshape(-1,11,64)
        e=self.anorm(e+self.exchange(e,e,e,need_weights=False)[0]).reshape(b,t,11,64)
        g=self.obs(torch.cat([e.mean(2),e.amax(2),(e*w[...,None]).sum(2),
                torch.stack([slot, w[:,:,-1],(w>0).sum(-1)/11,w.amax(-1)],-1)],-1))
        for block in self.blocks:g=block(g,mem,age)
        return e,self.norm(g)

    def sequence(self,market,w,a,y,p):
        b,t=a.shape
        start=torch.full_like(a[:,:1],2);shift=lambda v:torch.cat([torch.zeros_like(v[:,:1]),v[:,:-1]],1)
        prev=shift(p);mem=self.token(torch.cat([start,a[:,:-1]],1),shift(y),prev)
        steps=torch.arange(t,device=w.device)
        return self.context(market,w,prev,mem,steps[:,None]-steps[None,:],(steps[None,:]/78).expand(b,-1))

    def decode(self,e,c,y=None,weights=None,anchor=None):
        teacher=y is not None
        counts=self.count(c)
        if self.edit:
            old,oldn,oldq=self.fields(anchor)
            counts=self.keep_field(counts,self.keep_count(c),oldn-1,oldn>0)
        if teacher:seq,n,q=self.fields(y)
        else:n=counts.argmax(1)+1
        size=self.size(n);h=self.init(torch.cat([c,size],1)).tanh();prev=self.start.expand_as(h)
        used=torch.zeros((len(c),11),dtype=torch.bool,device=c.device);last=h
        rows=torch.arange(len(c),device=c.device);keys=self.read(e);chosen=[]
        orderloss=c.new_zeros(len(c));ratio=c.new_zeros(len(c))
        maxn=int(n.max())
        for j in range(maxn):
            h=self.ptr(prev+self.step.weight[j],h)
            scores=(keys*h[:,None]).sum(2)/8
            scores=scores.masked_fill(used,-1e4)
            if self.edit:
                ref=old[:,j]-1;valid=(ref>=0)&~used[rows,ref.clamp_min(0)]
                scores=self.keep_field(scores,self.keep_asset(h),ref,valid)
            ix=(seq[:,j]-1).clamp_min(0) if teacher else scores.argmax(1)
            active=n>j
            if teacher:
                orderloss+=F.cross_entropy(scores,ix,reduction='none')*active
            prev=e[rows,ix];last=torch.where(active[:,None],h+prev,last)
            if teacher and self.auxiliary:
                ratio+=F.smooth_l1_loss(self.ratio(last).squeeze(1).sigmoid(),weights[rows,ix],reduction='none',beta=.02)*active
            used=used|((F.one_hot(ix,11)>0)&active[:,None]);chosen.append((ix+1)*active)
        h=self.shape_init(torch.cat([c,size,last],1)).tanh();prev=self.shape_start.expand_as(h)
        qloss=c.new_zeros(len(c));parts=[];stages=self.stages[n]
        for j in range(int(stages.max())):
            h=self.shape_rnn(prev,h);logits=self.shape_out[j](h)
            if self.edit:logits=self.keep_field(logits,self.keep_weight(h),oldq[:,j],oldn==n)
            v=q[:,j] if teacher else logits.argmax(1)
            if teacher:qloss+=F.cross_entropy(logits,v,reduction='none')*(stages>j)
            prev=self.sbyte(v+256*j);parts.append(v*(stages>j))
        if teacher:
            loss=F.cross_entropy(counts,n-1)+(orderloss/n).mean()+(qloss/stages.clamp_min(1)).mean()
            if self.auxiliary:
                m=self.member(torch.cat([e,c[:,None].expand(-1,11,-1)],2)).squeeze(2)
                loss=loss+.5*F.binary_cross_entropy_with_logits(m,(weights>0).float())+2*(ratio/n).mean()
            return loss
        order=torch.stack(chosen,1);support=(order*self.pow12[:order.size(1)]).sum(1)
        shape=torch.zeros((len(n),8),dtype=torch.long,device=c.device)
        if parts:shape[:,:len(parts)]=torch.stack(parts,1)
        return torch.stack([support,(shape[:,:4]*self.pow256).sum(1),(shape[:,4:]*self.pow256).sum(1)],1)

    def loss(self,market,w,a,y,p,source=None):
        history=(a,y,p) if source is None else source
        e,c=self.sequence(market,w,*history)
        loss=F.binary_cross_entropy_with_logits(self.gate(c).squeeze(2),a.float())
        tr=a.bool()
        anchor=self.anchor_history(history[1])[tr] if self.edit else None
        return loss+self.decode(e[tr],c[tr],y[tr],p[tr],anchor) if tr.any() else loss

    def selection(self,e,c,anchor=None):
        g=self.gate(c).squeeze(-1)
        out=self.decode(e.reshape(-1,11,64),c.reshape(-1,WIDTH),anchor=None if anchor is None else anchor.reshape(-1,3))
        return g,out.reshape(*g.shape,3)

    def trigger(self,e,c):
        return self.gate(c).squeeze(-1)

def build(variant):
    if variant in ('post_hard','post_geometry','post_scenario'):
        from post_shape import PostShape
        return PostShape(geometry=variant!='post_hard')
    if variant in ('native_cold', 'native_warm', 'native_copy'):
        from native_decoder import NativePortfolioAR
        return NativePortfolioAR(copy_fields=variant == 'native_copy')
    if variant=='stop':
        from stop_decoder import StopAR
        return StopAR()
    return PortfolioAR(variant!='fields',variant=='keep_fields')
