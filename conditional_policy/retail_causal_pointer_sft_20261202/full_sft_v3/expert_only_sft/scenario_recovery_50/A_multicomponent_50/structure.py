"""Learn the number of positive components conditional on an expert TRADE."""
from pathlib import Path
import csv
import json
import math
import os
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
FEATURES=HERE.parent/'A_targeted_50'

class CountHead(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,6))
    def forward(self,x):
        z=self.net(x.float())
        return z[:,0],z[:,1:]

def dataset(name):
    d=torch.load(FEATURES/(name+'.pt'),weights_only=True,map_location='cpu',mmap=True)
    return {k:d[k].cuda() for k in ('x','score','old_one','n','days')}

def loss(net,x,n,wt):
    margin,conditional=net(x)
    multi=n>=2
    bce=F.binary_cross_entropy_with_logits(margin,multi.float(),weight=wt[multi.long()])
    ce=F.cross_entropy(conditional[multi],n[multi]-2)
    return bce+.40*ce

def cal_score(margin,th,n,mask,at_open):
    pred=margin>=th
    vals=[]
    for sample in (mask,mask&at_open):
        multi=n>=2;single=n==1
        sens=pred[sample&multi].float().mean()
        spec=(~pred[sample&single]).float().mean()
        vals.append(float((sens+spec)/2))
    return .5*(vals[0]+vals[1])

def train():
    torch.manual_seed(20261203);torch.set_num_threads(1)
    tr=dataset('train');val=dataset('forward')
    vx=val['x'];vn=val['n'].long()
    all_days=val['days'].unique().sort().values
    fit_mask=val['days']<all_days[len(all_days)//2]
    go_val=val['score']>=.08324527740478516
    open_val=torch.arange(len(vn),device='cuda')%78==0
    tr_ids=torch.where(tr['n']>0)[0];x=tr['x'][tr_ids];n=tr['n'][tr_ids].long()
    assert n.max()==6 and n.min()==1
    singles=(n==1).sum();multis=(n>=2).sum()
    wt=len(n)/(2*torch.stack([singles,multis]).float())
    net=CountHead(x.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.03)
    hist=[];best=float('inf')
    for epoch in range(1,51):
        net.train();opt.param_groups[0]['lr']=.0006*(.12+.88*(1+math.cos(math.pi*(epoch-1)/49))/2)
        sum_loss=0.
        for idx in torch.randperm(len(n),device='cuda').split(1024):
            v=loss(net,x[idx],n[idx],wt)
            opt.zero_grad();v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
            sum_loss+=float(v.detach())*len(idx)
        net.eval()
        with torch.no_grad():
            vi=fit_mask&(vn>0)
            valid=float(loss(net,vx[vi],vn[vi],wt))
        hist.append([epoch,sum_loss/len(n),valid])
        if valid<best:
            best=valid;chosen=epoch;torch.save(net.state_dict(),HERE/'best.pt')
        if epoch in (1,10,25,50):print('epoch',hist[-1],flush=True)
    with (HERE/'loss.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['epoch','train_loss','forward_validation_loss']);w.writerows(hist)
    net.load_state_dict(torch.load(HERE/'best.pt',weights_only=True));net.eval()
    with torch.no_grad():
        margin,_=net(vx); mask=(~fit_mask)&go_val&(vn>0)
        grid=torch.linspace(-4,4,161).tolist()
        # Equal contribution from opening and from all triggered expert trades.
        scores=[cal_score(margin,t,vn,mask,open_val) for t in grid]
        i=max(range(len(grid)),key=lambda i:(scores[i],-abs(grid[i])))
    lock=dict(threshold=grid[i],val_score=scores[i],criterion='mean of overall and opening single/multiple balanced accuracy on triggered expert trades',
              epochs=50,epoch=chosen,input=x.shape[1],train_trades=len(n),train_counts=torch.bincount(n).tolist(),
              seed=20261203,validation_days=len(all_days),calibration_points=int(mask.sum()))
    (HERE/'lock.json').write_text(json.dumps(lock,indent=2))
    print('LOCK',lock,flush=True)

if __name__=='__main__':train()
