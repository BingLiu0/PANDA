import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from paths import DATA
from generate import CODEC
from joint import Head
from shape_rvq import decode_shapes


def blob(a):
    return np.ascontiguousarray(a).view('V24').reshape(a.shape[:-1])


def decode_keys(keys):
    keys=np.asarray(keys).reshape(-1,3)
    order=keys[:,0,None]//12**np.arange(11)%12
    size=(order>0).sum(1);v=np.zeros((len(keys),11),'f4')
    for n in np.unique(size):
        if n==0:continue
        ids=np.flatnonzero(n==size)
        if n==1:w=np.ones((len(ids),1))
        else:
            stages=CODEC.selection[n]['stages']
            seq=np.concatenate([keys[ids,i,None]//256**np.arange(4)%256 for i in (1,2)],1)[:,:stages]
            w=decode_shapes(seq,CODEC.books[n],transform=CODEC.selection[n]['transform'])
        v[ids[:,None],order[ids,:n]-1]=w
    return v


def tensor(a):
    return torch.as_tensor(a,device='cuda')


class Quantizer:
    def __init__(self):
        self.books={n:tensor(np.asarray(b,dtype='f8')) for n,b in CODEC.books.items()}
    def encode(self,sorted_values,order,n):
        rows=len(n);digits=torch.arange(11,device=n.device)
        o=((order+1)*((digits[None,:]<n[:,None]).long())*(12**digits)).sum(1)
        stages=torch.zeros((rows,8),device=n.device,dtype=torch.long)
        for k in range(2,12):
            idx=torch.where(n==k)[0]
            if not len(idx):continue
            residual=sorted_values[idx,:k].double();residual=residual/residual.sum(1,keepdim=True)
            if CODEC.selection[k]['transform']=='sqrt':residual=residual.sqrt()
            for i,b in enumerate(self.books[k]):
                dist=(residual.square().sum(1,keepdim=True)+b.square().sum(1)-2*(residual@b.T)).clamp_min(0)
                j=dist.argmin(1);stages[idx,i]=j;residual=residual-b[j]
        power=256**torch.arange(4,device=n.device)
        return torch.stack([o,(stages[:,:4]*power).sum(1),(stages[:,4:]*power).sum(1)],1)


class Closed(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.core=Head(133,len(vocab),'joint');self.k=len(vocab)
        self.gate=nn.Sequential(nn.Linear(133,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,1))
    def forward(self,x,m,empty):
        return self.gate(x).squeeze(-1),self.core(x,m,empty)
    def loss(self,s,b,nat):
        m=s.m[b].long();y=s.y[b].long();a=s.a[b]
        gate,raw=self(s.x[b],m,s.empty);g=F.binary_cross_entropy_with_logits(gate[nat],a[nat].float())
        m=m[a];y=y[a];logp=raw[a].log_softmax(-1);copy=m==y[:,None]
        std=logp.gather(1,y.clamp_max(self.k)[:,None]).masked_fill(((y>=self.k)&copy.any(1))[:,None],-1e8)
        value=torch.cat([std,logp[:,self.k+1:].masked_fill(~copy,-1e8)],1).logsumexp(1)
        return g-value.mean()
    def propose(self,x,mem,mem_weights,empty,keys,quant,wide=True):
        gate,raw=self(x,mem,empty);p=raw.softmax(-1);common=p[:,:self.k].clone()
        cps=p[:,self.k+1:];common.scatter_add_(1,mem.clamp_max(self.k-1),cps*(mem<self.k))
        v,idx=common.topk(18 if wide else 1)
        hist=((mem[:,:,None]==mem[:,None,:])*cps[:,None,:]).sum(2)
        hist=hist.masked_fill((mem<self.k)|(mem==empty),-1)
        scores=torch.cat([v,hist],1);ids=torch.cat([idx,mem],1)
        pick=ids.gather(1,scores.argmax(1,keepdim=True)).squeeze(1)
        return gate,keys[pick],keys[ids],scores>=0


class Open(nn.Module):
    def __init__(self,banks):
        super().__init__()
        self.asset=nn.Sequential(nn.Linear(21,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,72))
        self.attn=nn.MultiheadAttention(72,4,batch_first=True,dropout=.10)
        self.norm=nn.LayerNorm(72)
        self.context=nn.Sequential(nn.Linear(157,144),nn.LayerNorm(144),nn.SiLU(),nn.Dropout(.12),nn.Linear(144,96))
        self.gate=nn.Linear(96,1);self.count=nn.Linear(96,11);self.size=nn.Embedding(12,16)
        self.member=nn.Sequential(nn.Linear(184,80),nn.SiLU(),nn.Linear(80,1))
        self.mix=nn.Sequential(nn.Linear(256,96),nn.LayerNorm(96),nn.SiLU())
        self.alloc=nn.Sequential(nn.Linear(168,64),nn.SiLU(),nn.Linear(64,1))
        self.shape=nn.Linear(96,65)
        self.register_buffer('banks',tensor(banks))
    def state(self,x,hist):
        a=x[:,:120].reshape(-1,10,12);cash=torch.zeros_like(a[:,:1]);cash[:,0,0]=x[:,121]
        a=torch.cat([a,cash],1);flag=torch.zeros_like(a[:,:,:1]);flag[:,-1]=1
        e=self.asset(torch.cat([a,hist.transpose(1,2),flag],2))
        e=self.norm(e+self.attn(e,e,e,need_weights=False)[0]);h=self.context(torch.cat([e.mean(1),e.amax(1),x[:,120:]],1))
        return e,h,self.gate(h).squeeze(1),self.count(h)
    def member_scores(self,e,h,n):
        cx=torch.cat([h,self.size(n)],1)
        return cx,self.member(torch.cat([e,cx[:,None].expand(-1,11,-1)],2)).squeeze(2)
    def allocation(self,e,cx,mask):
        pooled=(e*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        top=e.masked_fill(~mask[:,:,None],-1e4).amax(1)
        h=self.mix(torch.cat([cx,pooled,top],1))
        weights=self.alloc(torch.cat([e,h[:,None].expand(-1,11,-1)],2)).squeeze(2).masked_fill(~mask,-1e4).softmax(1)
        return weights,self.shape(h)
    def loss(self,s,b,nat):
        x=s.x[b];e,h,g,c=self.state(x,s.w[s.m[b].long()]);a=s.a[b]
        gl=F.binary_cross_entropy_with_logits(g[nat],a[nat].float())
        b=b[a];e=e[a];h=h[a];y=s.y[b].long();w=s.w[y];keep=w>0;n=keep.sum(1)
        cx,m=self.member_scores(e,h,n);pred,q=self.allocation(e,cx,keep)
        shape_id=s.shape[y];loss=F.cross_entropy(c[a],n-1)+F.binary_cross_entropy_with_logits(m,keep.float())
        loss+=F.cross_entropy(q,shape_id)+2*(pred-w).abs().sum(1).mean()
        # Train against the held-to-next-session path. Market futures are not inference inputs.
        path=s.path[s.slot[b].long()].gather(2,s.perm[b,None,:].long().expand(-1,s.path.shape[1],-1))
        before=s.fill_weights[b]
        def utility(v):
            f=torch.ones(len(v),device=v.device)
            for _ in range(3):f=1-.0005*(f[:,None]*v[:,:10]-before[:,:10]).abs().sum(1)
            nav=f[:,None]*(path*v[:,None,:]).sum(2)
            return nav[:,-1]-1-(nav.clamp_min(1).cummax(1).values-nav).amax(1)
        return gl+loss+12*(utility(w).detach()-utility(pred)).clamp_min(0).mean()

    def propose(self,x,mem,mem_weights,empty,keys,quant,wide=True):
        e,h,gate,count=self.state(x,mem_weights)
        # Each cardinality can propose new sets. Within a set, predict positions' weights directly.
        top=count.log_softmax(1).topk(4 if wide else 2);batch=len(x);ar=torch.arange(batch,device=x.device)
        scores=[];codes=[];valid=[]
        for c in range(top.indices.shape[1]):
            n=top.indices[:,c]+1;cx,m=self.member_scores(e,h,n)
            perm=m.argsort(1,descending=True);rank=perm.argsort(1)
            for variant in range(2 if wide else 1):
                mask=rank<n[:,None]
                if variant:
                    can=n<11
                    mask[ar,perm[ar,n-1]]=~can
                    mask[ar,perm[ar,n.clamp_max(10)]]=True
                weight,logit=self.allocation(e,cx,mask)
                values,order=weight.sort(dim=1,descending=True,stable=True)
                reg=quant.encode(values,order,n)
                basis=self.banks[n];known=basis[:,:,0]>=0
                # Last slot is the learned route to a continuous allocation for unseen shapes.
                shape=logit.masked_fill(~torch.cat([known,torch.ones_like(known[:,:1])],1),-1e5).log_softmax(1)
                supportscore=(torch.where(mask,F.logsigmoid(m),F.logsigmoid(-m))).mean(1)
                base=top.values[:,c]+supportscore
                v,j=shape[:,:64].topk(8 if wide else 1)
                for jx in range(j.shape[1]):
                    code=torch.cat([reg[:,:1],basis[ar,j[:,jx]]],1)
                    codes.append(code);valid.append(known[ar,j[:,jx]])
                    scores.append(base+v[:,jx])
                scores.append(base+shape[:,64]);valid.append(torch.ones_like(n,dtype=torch.bool));codes.append(reg)
        score=torch.stack(scores,1);allcodes=torch.stack(codes,1);ok=torch.stack(valid,1)
        # Quick deployment considers the top two counts and primary set. Wide proposals are monitored separately.
        primary_count=2;stride=(2*9 if wide else 2)
        primary=torch.arange(score.shape[1],device=score.device)
        if wide:
            primary=((primary//stride)<primary_count)&((primary%stride)<9)
        else:primary=primary>=0
        best=score.masked_fill(~(ok&primary[None,:]),-1e8).argmax(1)
        return gate,allcodes[ar,best],allcodes,ok
