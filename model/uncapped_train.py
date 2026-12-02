"""Two-GPU PPO for the new retail RL data. One outer action is one portfolio decision."""
import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from paths import DATA,HERE
from uncapped_policy import Policy,Candidates
from uncapped_rollout import Scenarios,rollout
from generate import CODEC
from joint_codec import pack


def dump(path,record):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def save(path,record):
    tmp=path.with_suffix('.tmp');torch.save(record,tmp);tmp.replace(path)


def fields(key):
    digit=[(int(key[0])//(12**i))%12 for i in range(11)]
    ordered=[i-1 for i in digit if i]
    stages=0 if len(ordered)==1 else CODEC.selection[len(ordered)]['stages']
    shape=[int(key[1+i//4])//(256**(i%4))%256 for i in range(stages)]
    return pack(ordered,11,shape)


def preflight(data,actor,proposer):
    from environment import PortfolioEnv
    # Test both the standard environment and the rollout ledger with the same action tape.
    ids=np.flatnonzero(data.horizon==1)[:4]
    env=lambda:PortfolioEnv(data.panel,data.profiles,data.z,int(ids[0]),CODEC)
    one=env();_,_,_,info=one.step(CODEC.encode(np.eye(11)[0]))
    assert np.isclose(one.w[0],1.) and info['legs']>0
    _,summary,tape=rollout(data,ids,actor,proposer,False,True)
    native=env()
    for action in tape:
        _,terminal,_,info=native.step(fields(action) if action is not None else None)
    observed=[info['net_return'],info['mdd'],terminal,info['legs']]
    np.testing.assert_allclose(summary[0,[0,2,3,5]],observed,atol=8e-7,rtol=0)
    return dict(standard_env_full_stock=float(one.w[0]),steps=len(tape),account=data.profiles[ids[0]]['id'],
                parity_error=float(np.max(np.abs(summary[0,[0,2,3,5]]-observed))))


def batches(data,epoch,cap,seed):
    rng=np.random.default_rng(seed+epoch);result=[]
    for horizon in (1,2,5):
        ids=rng.permutation(np.flatnonzero(data.horizon==horizon))
        result.extend(ids[i:i+cap] for i in range(0,len(ids),cap))
    rng.shuffle(result)
    return result


def shards(ids,rank,world):
    padded=np.pad(ids,(0,(-len(ids))%world),mode='edge')
    indices=np.arange(rank,len(padded),world)
    return padded[indices],indices<len(ids)


def metrics(rows):
    net,hold,mdd,r,rh,legs,allow,lb,db,go,fill,over,h=rows.T
    return dict(accounts=len(rows),net_pct=float(net.mean()*100),relative_return_pp=float((net-hold).mean()*100),
                mdd_pct=float(mdd.mean()*100),reward_pp=float(r.mean()*100),relative_utility_pp=float((r-rh).mean()*100),
                drawdown_breach_pct=float(db.mean()*100),frequency_breach_pct=float(lb.mean()*100),
                trade_signals=int(go.sum()),rebalances=int(fill.sum()),filled_legs=int(legs.sum()),targets_over_half=int(over.sum()))


def evaluate(data,model,proposer,rank,world):
    local=[]
    for h in (1,2,5):
        ids=np.flatnonzero(data.horizon==h)[rank::world]
        for chunk in np.array_split(ids,max(1,int(np.ceil(len(ids)/256)))):
            if len(chunk):
                _,rows,_=rollout(data,chunk,model,proposer,False)
                local.append(np.column_stack([chunk,rows]))
    allrows=[None]*world
    dist.all_gather_object(allrows,np.vstack(local))
    rows=np.vstack(allrows);rows=rows[np.argsort(rows[:,0])]
    np.testing.assert_array_equal(rows[:,0],np.arange(len(data.group)))
    arr=rows[:,1:];out=metrics(arr)
    out['by_days']={h:metrics(arr[arr[:,-1]==h]) for h in (1,2,5)}
    out['positive_allowance']=metrics(arr[arr[:,6]>0]);return out


def update(batch,design,model,optim,cfg):
    old=batch['old'];v=batch['v'];r=batch['r'];adv=torch.empty_like(r)
    following=torch.zeros_like(v[0]);trace=following
    for t in reversed(range(len(v))):
        trace=r[t]+following-v[t]+cfg.gae*trace
        adv[t]=trace;following=v[t]
    ret=(adv+v).flatten();adv=adv.flatten()
    # All accounts are visited once. Reweight account losses to the prescribed stratum proportions.
    weight=torch.as_tensor(design,device=v.device,dtype=v.dtype).expand_as(v).flatten()
    moments=torch.stack([weight.sum(),(adv*weight).sum(),(adv.square()*weight).sum()])
    dist.all_reduce(moments);mean=moments[1]/moments[0];std=(moments[2]/moments[0]-mean.square()).clamp_min(1e-7).sqrt()
    adv=(adv-mean)/std
    z={k:x.flatten(0,1) for k,x in batch.items() if k not in ('v','r')}
    total=0;stats=torch.zeros(4,device=v.device)
    for ep in range(cfg.passes):
        idx=torch.randperm(len(adv),device=v.device)
        for ii in idx.split(cfg.minibatch):
            lp,val,_=model(z['obs'][ii],z['w'][ii],z['bg'][ii],z['bs'][ii])
            logp=lp.gather(1,z['a'][ii,None]).squeeze(1)
            delta=logp-z['old'][ii]
            if total==0 and delta.detach().abs().max().item()>3e-4:
                raise RuntimeError('stored action probability differs from PPO replay')
            ratio=delta.exp()
            action=-torch.minimum(ratio*adv[ii],ratio.clamp(1-cfg.clip,1+cfg.clip)*adv[ii])
            baseline=.5*(val-ret[ii]).square()
            entropy=-(lp.exp()*lp).sum(1)
            loss=((action+.5*baseline-cfg.entropy*entropy)*weight[ii]).mean()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite PPO loss')
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optim.step()
            stats+=torch.stack([loss.detach(),((ratio-1)-delta).mean().detach(),entropy.mean().detach(),baseline.mean().detach()])
            total+=1
    dist.all_reduce(stats);return dict(zip(('loss','approx_kl','entropy','critic_mse_half'),(stats/(total*dist.get_world_size())).tolist())),total


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--per-gpu',type=int,default=128);ap.add_argument('--passes',type=int,default=2)
    ap.add_argument('--minibatch',type=int,default=2048);ap.add_argument('--lr',type=float,default=.0002)
    ap.add_argument('--gae',type=float,default=.97);ap.add_argument('--clip',type=float,default=.2)
    ap.add_argument('--entropy',type=float,default=.001);ap.add_argument('--seed',type=int,default=261201)
    ap.add_argument('--resume',action='store_true')
    cfg=ap.parse_args();rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=20))
    torch.manual_seed(cfg.seed);torch.cuda.manual_seed(cfg.seed)
    panel=dict(np.load(DATA/'market/panel.npz'));train=Scenarios('train',panel);val=Scenarios('validation',panel)
    proposer=Candidates();raw=Policy().cuda();model=DistributedDataParallel(raw,device_ids=[torch.cuda.current_device()])
    optim=torch.optim.AdamW(raw.parameters(),lr=cfg.lr,weight_decay=.001)
    out=cfg.out;out.mkdir(parents=True,exist_ok=True)
    def log(**row):
        if rank==0:
            row=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),**row)
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    best=-float('inf');next_epoch=1;next_batch=0;updates=0;steps=0
    if cfg.resume:
        ck=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        raw.load_state_dict(ck['policy']);optim.load_state_dict(ck['optimizer'])
        next_epoch,next_batch,best,updates,steps=[ck[k] for k in ('next_epoch','next_batch','best','updates','steps')]
    elif (out/'latest.pt').exists():raise RuntimeError('existing run needs --resume')
    cfgdict={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(cfg).items()}
    if rank==0 and not cfg.resume:dump(out/'config.json',dict(**cfgdict,world_size=world,sft='new_hybrid',single_stock_cap=None,
                          data=str(DATA),training_accounts=len(train.group),validation_accounts=len(val.group)))
    raw.eval()
    audit=preflight(train,raw,proposer);log(phase='preflight',world=world,**audit)
    if not cfg.resume:
        baseline=evaluate(val,raw,proposer,rank,world)
        best=baseline['relative_utility_pp']
        if rank==0:
            dump(out/'validation_0.json',baseline)
            save(out/'best.pt',dict(policy=raw.state_dict(),epoch=0,relative_utility_pp=best))
        log(phase='baseline',source='initialized actor, full natural validation',**baseline)
    def checkpoint(ep,k):
        if rank==0:save(out/'latest.pt',dict(policy=raw.state_dict(),optimizer=optim.state_dict(),next_epoch=ep,next_batch=k,
                                            best=best,updates=updates,steps=steps,config=cfgdict))
    for epoch in range(next_epoch,cfg.epochs+1):
        batches_ep=batches(train,epoch,cfg.per_gpu*world,cfg.seed)
        for k,ids in enumerate(batches_ep):
            if epoch==next_epoch and k<next_batch:continue
            seed=cfg.seed+epoch*100000+k*world+rank
            torch.manual_seed(seed);torch.cuda.manual_seed(seed)
            local,valid=shards(ids,rank,world)
            tic=time.monotonic();raw.eval();buf,records,_=rollout(train,local,raw,proposer,True)
            raw.train();stats,num=update(buf,train.design[local]*valid,model,optim,cfg)
            updates+=num;steps+=len(ids)*int(train.horizon[ids[0]])*78
            both=[None]*world;dist.all_gather_object(both,records[valid]);summary=metrics(np.vstack(both))
            if k==0 or (k+1)%4==0 or k+1==len(batches_ep):checkpoint(epoch,k+1)
            log(phase='train',epoch=epoch,batch=k+1,batches=len(batches_ep),optimizer_steps=updates,
                env_steps=steps,batch_seconds=round(time.monotonic()-tic,2),**stats,**summary)
        raw.eval();result=evaluate(val,raw,proposer,rank,world)
        if rank==0:
            dump(out/f'validation_{epoch}.json',result)
            if result['relative_utility_pp']>best:
                best=result['relative_utility_pp'];save(out/'best.pt',dict(policy=raw.state_dict(),epoch=epoch,relative_utility_pp=best))
        log(phase='validation',epoch=epoch,**result);checkpoint(epoch+1,0)
        dist.barrier()
    model_best=torch.load(out/'best.pt',map_location='cpu',weights_only=True);raw.load_state_dict(model_best['policy']);raw.eval()
    test=evaluate(Scenarios('test',panel),raw,proposer,rank,world)
    if rank==0:dump(out/'test.json',dict(best_epoch=model_best['epoch'],**test))
    log(phase='test_done',best_epoch=model_best['epoch'],**test);dist.destroy_process_group()


if __name__=='__main__':main()
