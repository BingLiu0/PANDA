"""Teacher-forced frequency-aware SFT adapter for the published ConditionalPolicy."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from locations import DATA_ROOT, RUN as HERE
from _policy import FrequencyPolicy, parent_policy, inputs, tensor
from data import Trajectories, Tape
import data as trajectory_module

def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    os.replace(tmp,path)

def cache(split):
    path=HERE/(split+'_inputs.pt')
    if path.exists():return
    torch.set_num_threads(1)
    # Tape reads files only during construction. Its feature code is shared with the base model.
    trajectory_module.DATA = DATA_ROOT / 'retail_sim_sft_rl_return_20261201'
    trajectory_module.ROOT = DATA_ROOT / 'retail_sft_p52_20261201/gate_v2'
    tape=Tape();parent=parent_policy()
    folder=HERE/'data'/split
    ds=Trajectories(split,tape,folder=folder)
    with np.load(folder/'trajectories.npz') as z:
        annual,remaining,cal=[tensor(z[k].astype('f4')) for k in ('annual','remaining','year_fraction')]
    parts={k:[] for k in ('local','global','ref','key')}
    for start in range(0,len(ds),16):
        idx=torch.arange(start,min(start+16,len(ds)),device='cuda')
        b=ds.batch(idx)
        args=(annual[idx],remaining[idx],cal[idx])
        l,g,ref=inputs(parent,b,*args)
        if start==0:
            end=18
            short=tuple(x[:,:end].clone().contiguous() for x in b)
            for x in short[2:]:x[:,-1]=0
            ls,gs,rs=inputs(parent,short,args[0],args[1][:,:end],args[2])
            torch.testing.assert_close(ref.view(len(idx),78,3)[:,end-1],rs.view(len(idx),end,3)[:,-1])
            torch.testing.assert_close(g.view(len(idx),78,16)[:,end-1],gs.view(len(idx),end,16)[:,-1],rtol=.001,atol=.001)
        for name,x in zip(parts,(l.half(),g.half(),ref,b[3].reshape(-1,3))):parts[name].append(x.cpu())
        if start%800==0:print('cache',split,start,len(ds),flush=True)
    payload={k:torch.cat(v) for k,v in parts.items()}
    assert torch.isfinite(payload['local']).all() and torch.isfinite(payload['global']).all()
    torch.save(payload,path.with_suffix('.tmp'));os.replace(path.with_suffix('.tmp'),path)

def load(split):
    return {k:v.cuda() for k,v in torch.load(HERE/(split+'_inputs.pt'),map_location='cpu',weights_only=True).items()}

def losses(m,d,idx):
    l,g,r,k=(d[n][idx] for n in ('local','global','ref','key'));l=l.float();g=g.float()
    y=k[:,0]>0; logits=m.logits(l,g)
    bce=F.binary_cross_entropy_with_logits(logits,y.float(),reduction='none')
    nll=torch.empty(0,device=l.device)
    if y.any():
        _,lp,_,_=m.generator.policy(l[y],g[y],r[y],action=k[y])
        order,_=m.generator.unpack(k[y]);num=(order>0).sum(1)
        nll=-lp/(1+num+m.generator.stages[num])
    return logits,bce,nll

@torch.no_grad()
def evaluate(m,d,threshold=None):
    m.eval();prob=[];codes=[];bce_sum=0.;field_sum=0.
    key=d['key'];n=len(key);y=(key[:,0]>0).cpu().numpy()
    for idx in torch.arange(n,device='cuda').split(2048):
        logits,bce,nll=losses(m,d,idx);bce_sum+=bce.sum().item();field_sum+=nll.sum().item()
        prob.extend(logits.sigmoid().cpu().numpy())
        code=m.generator.policy(d['local'][idx].float(),d['global'][idx].float(),d['ref'][idx],keys_only=True)[0]
        codes.append(code)
    eligible=(d['global'][:,5]>0).cpu().numpy();prob=np.array(prob)
    def metrics(cut):
        pred=(prob>=cut)&eligible;tp=(pred&y).sum();fp=(pred&~y).sum()
        return float(2*tp/max(1,y.sum()+pred.sum())),pred,int(tp),int(fp)
    if threshold is None:
        cuts=np.unique(np.r_[np.linspace(.01,.99,99),np.quantile(prob[eligible],np.linspace(.75,.999,75))])
        threshold=float(max(cuts,key=lambda c:metrics(c)[0]))
    f1,pred,tp,fp=metrics(threshold);hit=(torch.cat(codes)==key).all(1).cpu().numpy()&y
    return dict(threshold=threshold,points=n,trade=int(y.sum()),pred_trade=int(pred.sum()),eligible=int(eligible.sum()),
        tp=tp,fp=fp,precision=tp/max(1,tp+fp),recall=tp/max(1,int(y.sum())),f1=f1,
        fpr_eligible=fp/max(1,int((eligible&~y).sum())),accuracy=float(np.mean(pred==y)),
        trade_exact=float((pred&hit).sum()/max(1,y.sum())),given_trade_code_exact=float(hit.sum()/max(1,y.sum())),
        forced_no_quota=int((~eligible).sum()),bce=bce_sum/n,field_nll=field_sum/max(1,int(y.sum())))

def train(epochs):
    torch.manual_seed(812);torch.set_num_threads(1)
    tr=load('train');val=load('validation');model=FrequencyPolicy().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    truth=tr['key'][:,0]>0
    pos=torch.where(truth)[0];neg=torch.where(~truth)[0]
    best=-1.;run=HERE/'run';run.mkdir(exist_ok=True)
    for epoch in range(1,epochs+1):
        model.train();sum_loss=0.;steps=0
        shuffled=neg[torch.randperm(len(neg),device='cuda')]
        for ni in shuffled.split(1536):
            pi=pos[torch.randint(len(pos),(max(1,len(ni)//3),),device='cuda')]
            ix=torch.cat([ni,pi]);_,bce,field=losses(model,tr,ix)
            loss=bce.mean()+field.mean();opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            sum_loss+=loss.item();steps+=1
        v=evaluate(model,val)
        score=v['f1']+v['trade_exact']
        info=dict(epoch=epoch,train_sampled_loss=sum_loss/steps,validation=v)
        write(run/f'epoch_{epoch:02}.json',info)
        if score>best:
            best=score
            torch.save(dict(model=model.state_dict(),epoch=epoch,threshold=v['threshold']),run/'selected.tmp')
            os.replace(run/'selected.tmp',run/'selected.pt')
        print(json.dumps(info),flush=True)
    ck=torch.load(run/'selected.pt',weights_only=True);model.load_state_dict(ck['model'])
    result=evaluate(model,load('test'),ck['threshold']);write(run/'test.json',dict(epoch=ck['epoch'],test=result))
    print('test',result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('task');parser.add_argument('--epochs',type=int,default=50);args=parser.parse_args()
    if args.task=='fit':train(args.epochs)
    else:cache(args.task)
