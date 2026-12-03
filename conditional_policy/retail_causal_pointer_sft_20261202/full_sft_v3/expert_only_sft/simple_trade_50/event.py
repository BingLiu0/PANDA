"""Supervise the probability of an expert trade using recent event intervals and market moves."""
import sys
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import ROOT,fit
from cadence import calibrate
from train_simple import cache,SEED
from protocol import EPOCHS,UPDATES
from specialist import mlp

PERIODS=(1,2,4,8,16,32,64)
def signals(d):
    device=d['action'].device
    w=d['asset'][...,0].float()
    a=d['action'].float()
    count=d['count'].float()
    shift=F.pad(a[:,:-1],(1,0))
    nc=F.pad(count[:,:-1],(1,0))
    raw=d['asset'][:,:,:10,3:14].float()
    ret=raw[...,0]
    t=torch.arange(a.shape[1],device=device)
    parts=[d['glob'].float(),w.sort(-1,descending=True).values]
    for k in PERIODS:
        start=(t-k+1).clamp_min(0);len_=(t-start+1)[None]
        def avg(v):
            cs=F.pad(v.cumsum(1),(1,0)) if v.dim()==2 else F.pad(v.cumsum(1),(0,0,1,0))
            val=cs[:,t+1]-cs[:,start]
            return val/(len_ if v.dim()==2 else len_[...,None])
        past_w=w[:,(t-k).clamp_min(0)]
        diff=w-past_w
        market=avg(ret)
        parts.extend([avg(shift)[...,None],avg((nc==1).float())[...,None],avg((nc==2).float())[...,None],
                      diff.abs().sum(-1,keepdim=True),diff.abs().amax(-1,keepdim=True),
                      market.amax(-1,keepdim=True),market.amin(-1,keepdim=True),
                      (market*w[...,:10]).sum(-1,keepdim=True)])
    # Age of last six trades comes from the shifted native expert history.
    parts.extend([d['age'].float().log1p()/4.2,torch.where(d['age']<=64,d['past_count'],0).float()/11])
    return torch.cat(parts,-1).half()

class EventGate(nn.Module):
    def __init__(self,dim):
        super().__init__();self.f=mlp(dim,160,1,.22)
        nn.init.zeros_(self.f[-1].weight);nn.init.zeros_(self.f[-1].bias)
    def forward(self,x,prior):
        return prior+self.f(x.float()).squeeze(-1)

@torch.no_grad()
def emission(m,x,p,a):
    m.eval();z=torch.cat([m(x[i:i+128],p[i:i+128]) for i in range(0,len(x),128)])
    return z.cpu().numpy(),float(F.binary_cross_entropy_with_logits(z,a.float()))

def packed(split):
    d,days=cache(split);x=torch.cat([signals({k:v[i:i+128] for k,v in d.items()}) for i in range(0,len(days),128)])
    return x,d['native'][...,0],d['action'],days

def run():
    torch.set_num_threads(2);torch.manual_seed(SEED)
    tr,p,a,_=packed('train');e,pp,ea,ed=packed('pretrain');v,vp,va,vd=packed('validation')
    test,tp,ta,_=packed("test")
    m=EventGate(tr.shape[-1]).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.08)
    dates=[np.flatnonzero(ed==day) for day in np.unique(ed)]
    folder=ROOT/'event';folder.mkdir(exist_ok=True);hist=[]
    for ep in range(EPOCHS+1):
        if ep:
            m.train();rng=np.random.default_rng(SEED+ep);tick=time.monotonic()
            for j,ix in enumerate(torch.as_tensor(rng.permutation(len(tr)),device='cuda').split(32),1):
                step=(ep-1)*313+j;opt.param_groups[0]['lr']=.0003*min(1,step/60)*(.1+.9*(1+math.cos(math.pi*step/UPDATES))/2)
                ei=torch.tensor([rng.choice(dates[k]) for k in rng.integers(len(dates),size=16)],device='cuda')
                y=torch.cat([a[ix],ea[ei]]).float()
                z=m(torch.cat([tr[ix],e[ei]]),torch.cat([p[ix],pp[ei]]))
                loss=F.binary_cross_entropy_with_logits(z,y)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                if j==1 or j%50==0 or j==313:fit.write(folder/'progress.json',dict(epoch=ep,step=j,stage='train',batch_loss=float(loss.detach()),seconds_per_step=(time.monotonic()-tick)/j))
        _,tr_loss=emission(m,tr,p,a);scores,val_loss=emission(m,v,vp,va)
        _,te_loss=emission(m,test,tp,ta)
        val=calibrate(va.cpu().numpy(),scores,vd)
        hist.append(dict(epoch=ep,val=val,loss=dict(train=tr_loss,validation=val_loss,test=te_loss)))
        fit.write(folder/'epochs.json',hist);fit.save(folder/f'epoch_{ep:02}.pt',dict(model=m.state_dict()))
        print(ep,hist[-1],flush=True)
    best=max(hist[1:],key=lambda row:(row['val']['acc'],-row['loss']['validation']))
    ck=folder/f"epoch_{best['epoch']:02}.pt"
    fit.write(folder/'selection.json',dict(**best,checkpoint=ck.name,sha256=fit.digest(ck)))
    fit.write(folder/'progress.json',dict(epoch=EPOCHS,step=313,stage='complete'))

if __name__=='__main__':run()
