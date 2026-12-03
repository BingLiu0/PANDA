"""Autoregressive simple-portfolio head for the fixed portfolio tokenizer."""
import torch
from torch import nn
from torch.nn import functional as F

def mlp(d,h,out,drop=.12):
    return nn.Sequential(nn.Linear(d,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,out))

def take(v,ix):
    return v[torch.arange(len(ix),device=v.device),ix]

class SimpleHead(nn.Module):
    def __init__(self,glob,asset,centers,arm):
        super().__init__()
        self.arm=arm
        self.market=mlp(asset,48,32)
        self.account=mlp(glob+96,128,80)
        self.encoder=mlp(112,64,48)
        self.front=nn.Linear(80,4)
        self.first=mlp(48,48,2)
        self.second=mlp(48*3,64,1)
        self.distribution=mlp(48*3+80,96,256)
        self.kernel=mlp(48*3+80,64,8)
        self.hist=mlp(5,16,1)
        self.register_buffer("centers",centers)
        self.register_buffer("stable_code",torch.ones(256,dtype=torch.bool))
        nn.init.zeros_(self.front.weight);nn.init.zeros_(self.front.bias)

    def encode(self,rows):
        x=rows["glob"].float()
        raw=rows["asset"].float()
        w=raw[...,0]
        e=self.market(raw)
        ctx=self.account(torch.cat([x,e.mean(1),e.amax(1),(e*w[...,None]).sum(1)],-1))
        h=self.encoder(torch.cat([e,ctx[:,None].expand(-1,11,-1)],-1))
        old=rows["native"].float()
        z=self.front(ctx)
        gate=old[:,0]+z[:,0]
        count=torch.stack([old[:,1],old[:,2],old[:,3:].logsumexp(-1)],-1)+z[:,1:]
        return gate,count,ctx,h

    def pointers(self,h,first=None):
        initial=self.first(h)
        if first is None:return initial
        one=take(h,first)[:,None].expand_as(h)
        second=self.second(torch.cat([one,h,one*h],-1)).squeeze(-1)
        return second.masked_fill(F.one_hot(first,11).bool(),-1.e4)

    def weights(self,rows,ctx,h,first,second):
        h1=take(h,first);h2=take(h,second)
        both=torch.cat([h1,h2,h1*h2,ctx],-1)
        logits=self.distribution(both).masked_fill(~self.stable_code,-1.e4)
        base=logits.log_softmax(-1)
        if self.arm=="direct":return base
        w=rows['asset'][...,0].float()
        a=take(w,first);b=take(w,second)
        old=rows['past_order'].long()-1
        byte=rows['past_byte'].long()
        age=rows['age'].float()
        valid=(age<=64)&(rows['past_count']==2)
        matched=(old[...,0]==first[:,None])&(old[...,1]==second[:,None])
        same0=(old[...,0]==first[:,None]);same1=(old[...,1]==second[:,None])
        feature=torch.stack([matched.float(),same0.float(),same1.float(),age/65,age.clamp_min(1).rsqrt()],-1)
        scores=self.hist(feature).squeeze(-1)-age.log1p()*.45
        copy=torch.zeros_like(base).scatter_add(-1,byte,scores.masked_fill(~valid,-10000.).softmax(-1)*valid)
        controls=self.kernel(both)
        centers=self.centers[None,:]
        anchors=torch.stack([a/(a+b).clamp_min(1.e-7),a,1-b,.5*torch.ones_like(a)],-1).clamp(.5,1)
        sigma=.001+.045*controls[:,5:6].sigmoid()
        distance=(anchors[...,None]-centers[:,None,:]).abs()
        geom=(-distance/sigma[...,None]).masked_fill(~self.stable_code,-1.e4).softmax(-1)
        alpha=torch.cat([controls[:,:5],controls[:,6:7]],-1)
        alpha[:,-1]=alpha[:,-1].masked_fill(~valid.any(1),-10000.)
        mix=alpha.softmax(-1)
        p=base.exp()*mix[:,:1]+(geom*mix[:,1:5,None]).sum(1)+copy*mix[:,5:]
        return p.clamp_min(1.e-30).log()

    def loss(self,r):
        gate,size,ctx,h=self.encode(r)
        a=r['action'].bool();n=r['count'].long()
        simple=a&(n<=2);pair=n==2
        loss=F.binary_cross_entropy_with_logits(gate,a.float())
        if a.any():loss=loss+.6*F.cross_entropy(size[a],(n[a]-1).clamp_max(2))
        if simple.any():
            pos=r['order'].long()-1
            first=self.pointers(h[simple])
            y=n[simple]-1
            logits=first.gather(-1,y[:,None,None].expand(-1,11,1)).squeeze(-1)
            loss=loss+F.cross_entropy(logits,pos[simple,0])
            if pair.any():
                sub={k:v[pair] for k,v in r.items()}
                f,s=pos[pair,0],pos[pair,1]
                loss=loss+F.cross_entropy(self.pointers(h[pair],f),s)
                loss=loss+F.nll_loss(self.weights(sub,ctx[pair],h[pair],f,s),r['byte'][pair].long())
        return loss

    def generate(self,r):
        gate,size,ctx,h=self.encode(r)
        first=self.pointers(h)
        s=first[...,0].argmax(-1)
        f=first[...,1].argmax(-1)
        b=self.pointers(h,f).argmax(-1)
        digit=self.weights(r,ctx,h,f,b).argmax(-1)
        return gate,size,s,f,b,digit
