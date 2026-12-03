"""Separate causal opportunity detector; auxiliary horizons are supervised training targets only."""
import math
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import ROOT,fit,validation_dates
from train_simple import cache,SEED
from protocol import EPOCHS,UPDATES
from specialist import mlp

class Cadence(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.input=nn.Linear(66,48)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,48)) for _ in range(6)])
        self.present=mlp(d+48,96,3)
        nn.init.zeros_(self.present[-1].weight);nn.init.zeros_(self.present[-1].bias)
    def forward(self,r):
        asset=r['asset'].float()
        raw=asset[:,:,:10,3:14]
        w=asset[...,0]
        a=r['action'].float()
        prev=F.pad(a[:,:-1],(1,0))
        countprev=F.pad(r['count'][:,:-1].long(),(1,0))
        last=F.one_hot(countprev.clamp(0,11),12).float()
        x=torch.cat([raw.mean(-2),raw.std(-2),raw.amax(-2),raw.amin(-2),
                     w.sort(descending=True).values[...,:7],last,prev[...,None],
                     w[...,10:],(w>1.e-8).sum(-1,keepdim=True)/11],-1)
        h=self.input(x)
        for i,layer in enumerate(self.layers):
            lag=2**i
            preceding=F.pad(h,(0,0,lag,0))[:,:h.shape[1]]
            h=h+.4*layer(torch.cat([h,preceding],-1))
        z=self.present(torch.cat([r['glob'].float(),h],-1))
        return z+r['native'][...,:1]

def loss_for(z,a,arm):
    a=a.float()
    loss=F.binary_cross_entropy_with_logits(z[...,0],a)
    if arm=='wide':
        for j,k in enumerate((3,8),1):
            has=a.unfold(1,k,1).amax(-1)
            loss=loss+.12*F.binary_cross_entropy_with_logits(z[:,:has.shape[1],j],has)
    return loss

@torch.no_grad()
def get(m,d,arm):
    m.eval();outs=[];total=0.
    for ix in torch.arange(len(d['action']),device='cuda').split(64):
        r={k:v[ix] for k,v in d.items()};z=m(r)
        total+=float(loss_for(z,r['action'],arm))*len(ix);outs.append(z[...,0].cpu().numpy())
    return np.concatenate(outs),total/len(d['action'])

def rate(a,g,t):
    d=g>=t;a=a.astype(bool)
    return dict(acc=float((a==d).mean()),recall=float((a&d).sum()/a.sum()),
                precision=float((a&d).sum()/max(1,d.sum())),threshold=float(t))

def calibrate(y,g,days):
    cal=validation_dates(days)
    a=y[cal].flatten().astype(bool);s=g[cal].ravel()
    ix=np.argsort(-s,kind="stable");ends=np.r_[np.where(np.diff(s[ix])!=0)[0],len(ix)-1]
    tp=a[ix].cumsum()[ends];acc=(2*tp+(~a).sum()-ends-1)/len(ix)
    t=s[ix[ends[acc.argmax()]]]
    return rate(y[~cal],g[~cal],t)

def main(arm):
    folder=ROOT/arm;folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED);torch.set_num_threads(2)
    tr,_=cache('train');va,d=cache('validation');pre,pd=cache('pretrain')
    test,_=cache('test')
    y=va['action'].cpu().numpy()
    m=Cadence(tr['glob'].shape[-1]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.00035,weight_decay=.05)
    dayrows=[np.where(pd==day)[0] for day in np.unique(pd)]
    hist=[]
    for ep in range(EPOCHS+1):
        if ep:
            m.train();rng=np.random.default_rng(SEED+ep);now=time.monotonic()
            for j,ix in enumerate(torch.as_tensor(rng.permutation(len(tr['action'])),device='cuda').split(32),1):
                step=(ep-1)*313+j
                lr=.00035*(step/48 if step<=48 else .10+.90*(1+math.cos(math.pi*(step-48)/(UPDATES-48)))/2)
                opt.param_groups[0]['lr']=lr
                pi=torch.tensor([rng.choice(dayrows[k]) for k in rng.integers(len(dayrows),size=32 if arm=="wide" else 8)],device='cuda')
                r={k:torch.cat([tr[k][ix],pre[k][pi]]) for k in ('glob','asset','native','action','count')}
                loss=loss_for(m(r),r['action'],arm)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                if j==1 or j%50==0 or j==313:fit.write(folder/'progress.json',dict(epoch=ep,step=j,stage='train',batch_loss=float(loss.detach()),seconds_per_step=(time.monotonic()-now)/j))
        g,val=get(m,va,arm);_,tr_loss=get(m,tr,arm);_,te_loss=get(m,test,arm)
        v=calibrate(y,g,d)
        hist.append(dict(epoch=ep,val=v,loss=dict(train=tr_loss,validation=val,test=te_loss)))
        fit.write(folder/'epochs.json',hist);fit.save(folder/f'epoch_{ep:02}.pt',dict(model=m.state_dict()))
        print(ep,tr_loss,val,te_loss,v,flush=True)
    best=max(hist[1:],key=lambda r:(r['val']['acc'],-r['loss']['validation']))
    f=folder/f"epoch_{best['epoch']:02}.pt"
    fit.write(folder/'selection.json',dict(**best,checkpoint=f.name,sha256=fit.digest(f)))
    fit.write(folder/'progress.json',dict(epoch=EPOCHS,step=313,stage='complete'))

if __name__=='__main__':main(sys.argv[1])
