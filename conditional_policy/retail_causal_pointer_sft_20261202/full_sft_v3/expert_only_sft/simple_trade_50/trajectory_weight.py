"""Conditional density of the next two-asset weight with causal extrapolation from recent trades."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from specialist import SimpleHead,mlp,take

class TrajectoryWeight(SimpleHead):
    def __init__(self,g,a,centers):
        super().__init__(g,a,centers,'anchored')
        self.requires_grad_(False)
        self.velocity=mlp(14,48,6,.12)
        self.blend=mlp(80+96,48,1,.12)
        nn.init.constant_(self.blend[-1].bias,-1.5)
    def train(self,mode=True):
        super().train(False);self.velocity.train(mode);self.blend.train(mode)
        return self
    def weights(self,r,ctx,h,first,second):
        base=super().weights(r,ctx,h,first,second)
        w=r['asset'][...,0].float()
        a,b=take(w,first),take(w,second)
        ha=r['past_order'].long()-1
        f,s=first[:,None],second[:,None]
        age=r['age'].float()
        ok=(r['past_count']==2)&(age<=64)
        v=self.centers[r['past_byte'].long()]
        straight=(ha[...,0]==f)&(ha[...,1]==s)
        reverse=(ha[...,0]==s)&(ha[...,1]==f)
        valid=ok&(straight|reverse)
        weight=torch.where(straight,v,1-v)
        # Rows without a matched event explicitly carry no information about it.
        weight=torch.where(valid,weight,0.);age=torch.where(valid,age,65.)
        idx=age.argsort(-1)[:,:2];ts=age.gather(1,idx);past=weight.gather(1,idx)
        z=past[:,0];old=past[:,1]
        has=ts[:,0]<=64;both=ts[:,1]<=64
        slope=torch.where(both,(z-old)/(ts[:,1]-ts[:,0]).clamp_min(1),0.)
        current=a/(a+b).clamp_min(1e-8)
        forecast=(z+slope*ts[:,0]).clamp(.5,1.)
        feature=torch.stack([a,b,a+b,current,has.float(),both.float(),z,old,ts[:,0]/65,ts[:,1]/65,
                             slope,current-z,forecast,(first==10).float()],-1)
        adjust=self.velocity(feature)
        bank=self.centers[None,None,:]
        centers=torch.stack([current,torch.where(has,z,current),torch.where(both,forecast,current)],1)
        centers=(centers+.05*adjust[:,:3].tanh()).clamp(.5,1)
        scales=(.00035+.06*adjust[:,3:].sigmoid())[:,:,None]
        distance=(bank-centers[:,:,None]).abs()
        lprob=(-distance/scales).masked_fill(~self.stable_code,-1e4).log_softmax(-1)
        flags=torch.stack([torch.ones_like(has),has,both],1)
        p=(lprob.exp()*flags[:,:,None]).sum(1)/flags.sum(1,keepdim=True)
        blend=self.blend(torch.cat([ctx,take(h,first),take(h,second)],1)).sigmoid()
        return ((1-blend)*base.exp()+blend*p).clamp_min(1e-30).log()

    def loss(self,r):
        pair=r['count']==2
        if not pair.any():return 0.*self.blend[-1].weight.sum()
        data={k:v[pair] for k,v in r.items()}
        _,_,ctx,h=self.encode(data)
        f,s=(data['order'].long()-1).unbind(-1)
        q=self.weights(data,ctx,h,f,s)
        idx=data['byte'].long()
        # Conditional exact code CE plus probability-weighted decoded weight error.
        abs_error=(self.centers[None]-self.centers[idx,None]).abs()
        return F.nll_loss(q,idx)+.5*(q.exp()*abs_error).sum(1).mean()
