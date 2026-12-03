"""Shared causal encoder trained on the current trade event and expert utility advantage."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import math,time
from common import ROOT,fit
from event import packed
from cadence import calibrate
from specialist import mlp
from protocol import EPOCHS,UPDATES
from train_simple import SEED

class ValueGate(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.features=mlp(dim,128,64,.18)
        self.output=nn.Linear(64,3)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x,prior):
        out=self.output(self.features(x.float()))
        return torch.cat([out[...,:1]+prior[...,None],out[...,1:]],dim=-1)

def objective(z,a,v):
    a=a.float()
    binary=F.binary_cross_entropy_with_logits(z[...,0],a)
    mag=F.smooth_l1_loss(z[...,1],v)
    clear=F.binary_cross_entropy_with_logits(z[...,2],(v>math.log1p(10)).float())
    return binary+.15*mag+.12*clear

@torch.inference_mode()
def emission(m,x,p,a,v):
    m.eval();z=torch.cat([m(x[i:i+128],p[i:i+128]) for i in range(0,len(x),128)])
    return z[...,0].cpu().numpy(),float(objective(z,a,v))

def run():
    torch.set_num_threads(2);torch.manual_seed(SEED)
    def data(s):
        x,p,a,d=packed(s);v=torch.tensor(np.log1p(np.load(ROOT/f'gain_{s}.npy')),device='cuda')
        assert v.shape==a.shape
        return x,p,a,v,d
    x,p,a,v,_=data('train');ex,ep,ea,ev,ed=data('pretrain');va=data('validation');te=data('test')
    m=ValueGate(x.shape[-1]).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00035,weight_decay=.08)
    dates=[np.flatnonzero(ed==d) for d in np.unique(ed)]
    folder=ROOT/'value';folder.mkdir(exist_ok=True);hist=[]
    for e in range(EPOCHS+1):
        if e:
            m.train();rng=np.random.default_rng(SEED+e);tick=time.monotonic()
            for j,ix in enumerate(torch.as_tensor(rng.permutation(len(x)),device='cuda').split(32),1):
                step=(e-1)*313+j;opt.param_groups[0]['lr']=.00035*min(1,step/60)*(.1+.9*(1+math.cos(math.pi*step/UPDATES))/2)
                i=torch.tensor([rng.choice(dates[k]) for k in rng.integers(len(dates),size=16)],device='cuda')
                z=m(torch.cat([x[ix],ex[i]]),torch.cat([p[ix],ep[i]]))
                loss=objective(z,torch.cat([a[ix],ea[i]]),torch.cat([v[ix],ev[i]]))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                if j==1 or j%50==0 or j==313:fit.write(folder/'progress.json',dict(epoch=e,step=j,stage='train',batch_loss=float(loss.detach()),seconds_per_step=(time.monotonic()-tick)/j))
        _,tr_loss=emission(m,x,p,a,v);sc,vl=emission(m,*va[:4]);_,tl=emission(m,*te[:4])
        val=calibrate(va[2].cpu().numpy(),sc,va[4])
        hist.append(dict(epoch=e,val=val,loss=dict(train=tr_loss,validation=vl,test=tl)))
        fit.write(folder/'epochs.json',hist);fit.save(folder/f'epoch_{e:02}.pt',dict(model=m.state_dict()))
        print(e,hist[-1],flush=True)
    best=max(hist[1:],key=lambda r:(r['val']['acc'],-r['loss']['validation']))
    ck=folder/f"epoch_{best['epoch']:02}.pt";fit.write(folder/'selection.json',dict(**best,checkpoint=ck.name,sha256=fit.digest(ck)))
    fit.write(folder/'progress.json',dict(stage='complete',epoch=EPOCHS,step=313))

if __name__=='__main__':run()
