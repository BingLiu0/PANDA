"""Learn a causal mixture of precise two-asset weight anchors over the current trading day."""
import torch
from torch import nn
from torch.nn import functional as F
from specialist import SimpleHead,mlp,take
from common import ROOT,read

LAGS=(0,1,2,3,4,6,8,12,16,24,32,48,63)

def add_lags(d):
    w=d['asset'][...,0].contiguous()
    t=torch.arange(w.shape[1],device=w.device)
    j=t[:,None]-torch.tensor(LAGS,device=w.device)
    d['w_lags']=w[:,j.clamp_min(0)].transpose(-2,-1).masked_fill(j[None,:,None,:]<0,-1.)
    return d

class TraceHead(SimpleHead):
    def __init__(self,g,a,centers):
        super().__init__(g,a,centers,'anchored')
        self.requires_grad_(False)
        self.trace_weight=mlp(12,32,1,.08)
        self.trust=mlp(80+96,48,1,.08)
        nn.init.zeros_(self.trust[-1].weight);nn.init.constant_(self.trust[-1].bias,-1.8)
    def train(self,mode=True):
        super().train(False)
        self.trace_weight.train(mode);self.trust.train(mode)
        return self

    def anchors(self,r,one,two):
        hist=r['w_lags'].float()
        a,b=take(hist,one),take(hist,two)
        valid=a>=0
        d=(a+b).clamp_min(1.e-8)
        raw=torch.stack([a/d,a,1-b],-1)
        prev_a=a[:,:1];prev_b=b[:,:1]
        lag=torch.tensor(LAGS,device=a.device,dtype=a.dtype).log1p()/4.2
        aa,bb,lag= torch.broadcast_tensors(a,b,lag)
        meta=torch.stack([aa,bb,aa+bb,aa-bb,aa-prev_a,bb-prev_b,lag,(aa>0).float(),(bb>0).float()],-1)
        types=F.one_hot(torch.arange(3,device=a.device),3).float().expand(*a.shape,3,3)
        feat=torch.cat([meta[...,None,:].expand(*a.shape,3,9),types],-1)
        use=(valid[...,None]&(raw>=.5)&(raw<1.)&(d[...,None]>1.e-7))
        stable=torch.where(self.stable_code)[0]
        val,ix=self.centers[stable].sort()
        place=torch.searchsorted(val,raw.contiguous()).clamp(1,len(val)-1)
        index=torch.where((val[place]-raw).abs()<(val[place-1]-raw).abs(),place,place-1)
        return stable[ix[index]].flatten(1),use.flatten(1),feat.flatten(1,2)

    def weights(self,r,ctx,h,first,second):
        base=super().weights(r,ctx,h,first,second)
        ids,valid,feat=self.anchors(r,first,second)
        scores=self.trace_weight(feat).squeeze(-1)
        mix=torch.zeros_like(base).scatter_add(-1,ids,scores.masked_fill(~valid,-1.e4).softmax(-1)*valid)
        u=self.trust(torch.cat([ctx,take(h,first),take(h,second)],-1)).sigmoid()*valid.any(-1,keepdim=True)
        return (base.exp()*(1-u)+u*mix).clamp_min(1.e-30).log()
