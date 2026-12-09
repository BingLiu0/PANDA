"""Recompute each teacher prefix with a spendable annual rebalance budget."""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from locations import DATA_ROOT as ROOT, RELEASE, RUN as HERE
SRC = ROOT / 'retail_sim_sft_rl_20261130/sft_market_diversity_v1'
BASE = ROOT / 'retail_sim_sft_rl_return_20261201'
EXPERT = RELEASE.parent / 'conditional_policy' / 'retail_sft_p52_20261201/gate_v2/multicomponent/account_open_v1'
sys.path.insert(0, str(EXPERT))
from build_expert import Solver, drift, value
from generate import CODEC, fixed_paths
from dataset import post_fee

def setup(split):
    global src, profiles, panel, vocab, decoded, folder, calibration
    folder = HERE/'data'/split
    (folder/'parts').mkdir(parents=True, exist_ok=True)
    d = SRC/'data'/split
    profiles = [json.loads(line) for line in (d/'accounts.jsonl').read_text().splitlines()]
    with np.load(d/'trajectories.npz') as f:
        src = {k:f[k] for k in ('group','day','pool','initial','windows','portfolio_code','action','horizon')}
    with np.load(SRC/'pretrain/panel.npz' if split=='pretrain' else BASE/'market/panel.npz') as f:
        panel = {k:f[k] for k in ('bars','fill','at_open','delayed','dates','symbols')}
    vocab = json.loads((d/'portfolio_codebook.json').read_text())
    decoded = np.stack([CODEC.decode(k,10) for k in vocab])
    calibration = HERE/('pretrain_prices.npy' if split=='pretrain' else 'train_prices.npy')

def inputs(g):
    ids = np.flatnonzero(src['group']==g)
    d,p = src['day'][g],src['pool'][g]
    prior = panel['bars'][d-1,-1,p,3].astype(float)
    close = panel['bars'][d:d+2,:,:,3][:,:,p].reshape(156,10).astype(float)
    fill = panel['fill'][d][:,p].astype(float)
    delay = panel['delayed'][d][:,p].astype(float)
    return ids,d,p,prior,close,fill,delay,fixed_paths(close,fill,panel['at_open'][d+1][:,p])

def calibrate():
    # One opening account per pool. Value its day-best archived expert proposal
    # against retaining the original shares. Equal weight per sampled pool/day.
    sample = np.random.default_rng(812).choice(len(src['day']),min(600,len(src['day'])),replace=False)
    peaks=[]
    for g in sample:
        ids,d,p,prior,close,fill,delay,paths=inputs(g)
        initial=src['initial'][ids[:1]]
        gains=[0.]
        for t,path in enumerate(paths):
            ids_t=src['portfolio_code'][ids,t]
            valid=np.unique(ids_t[ids_t>=0])
            if not len(valid):continue
            before=drift(initial,fill[t]/prior)[0]
            ref=value(before,before,path)[0][0]
            candidates=decoded[valid]
            gain=value(np.broadcast_to(before,candidates.shape),candidates,path)[0].max()-ref
            gains.append(gain)
        peaks.append(max(gains))
    np.save(calibration,np.sort(peaks))

def generate(g):
    dest=folder/'parts'/f'{g:05}.npz'
    if dest.exists():return
    ids,d,p,prior,cl,fill,delay,paths=inputs(g)
    n=len(ids); w=src['initial'][ids].copy()
    annual=np.array([profiles[i]['annual_leg_budget'] for i in ids],int)
    remaining=annual.copy()
    date=panel['dates'][d].astype('datetime64[D]')
    yr=date.astype('datetime64[Y]')
    frac=float((date-yr.astype('datetime64[D]')).astype(int))/float(((yr+1).astype('datetime64[D]')-yr.astype('datetime64[D]')).astype(int))
    days_left=max(1,252*(1-frac))
    distribution=np.load(calibration)
    slots=(n,78)
    actions=np.zeros(slots,bool); before_quota=np.zeros(slots,np.int16)
    cost=np.zeros(slots,np.float32); gains=np.zeros(slots,np.float32)
    weights=np.zeros((*slots,11),np.float32); targets=np.empty_like(weights)
    tokens=np.full((*slots,12),-1,np.int32); nav=np.ones((n,79))
    last=np.full((n,11),np.nan)
    for t,path in enumerate(paths):
        prev=prior if not t else cl[t-1]
        weights[:,t]=drift(w,(prev if not t else delay[t-1])/prev)[0]
        ef,until=drift(w,fill[t]/prev)
        base=value(ef,ef,path)[0]
        before_quota[:,t]=remaining
        rate=remaining/max(1.,days_left-t/78)
        threshold=.0001+np.quantile(distribution,1-np.minimum(1.,rate))/np.maximum(1.,rate)
        cost[:,t]=threshold
        winner=ef.copy(); fee=np.ones(n)
        upper=path[-1].max()-1-base
        indices=np.flatnonzero((remaining>0)&(upper>threshold))
        if len(indices):
            solver=Solver(path)
            original=src['portfolio_code'][ids,t]
            options=np.unique(original[original>=0])
            continuous=np.stack([solver.solve(ef[i]) for i in indices])
            keys,values=CODEC.roundtrip_many([dict(weights=v,pool_size=10) for v in continuous])
            for j,i in enumerate(indices):
                cand=np.vstack([values[j],decoded[options]])
                codes=[keys[j]]+[vocab[k] for k in options]
                util,factors=value(np.broadcast_to(ef[i],cand.shape),cand,path)
                repeat=((cand>0)==(last[i]>0)).all(1)&(abs(cand-last[i])<=1e-8).all(1)
                util[repeat]=-np.inf
                k=int(np.argmax(util)); gain=util[k]-base[i]
                if gain>threshold[i]:
                    winner[i]=last[i]=cand[k]; fee[i]=factors[k]; remaining[i]-=1
                    actions[i,t]=True;gains[i,t]=gain;tokens[i,t,:len(codes[k])]=codes[k]
        targets[:,t]=winner
        w,after=drift(winner,cl[t]/fill[t])
        nav[:,t+1]=nav[:,t]*until*fee*after
    # Independent share/cash replay, including pre-decision weights and every fee.
    q=src['initial'][ids,:10]/prior; cash=src['initial'][ids,10].copy()
    visited=np.full_like(last,np.nan)
    for t in range(78):
        visible=prior if t==0 else delay[t-1]
        marked=np.column_stack((q*visible,cash))
        np.testing.assert_allclose(marked/marked.sum(1)[:,None],weights[:,t],atol=1e-6)
        for i in np.flatnonzero(actions[:,t]):
            target=CODEC.decode(tokens[i,t][tokens[i,t]>=0].tolist(),10)
            np.testing.assert_allclose(target,targets[i,t],atol=1e-7)
            assert not np.allclose(visited[i],target,rtol=0,atol=1e-8) or not np.array_equal(visited[i]>0,target>0)
            visited[i]=target
            marked=np.r_[q[i]*fill[t],cash[i]]; total=marked.sum()
            net=total*post_fee(marked[None]/total,target[None])[0]
            q[i]=net*target[:10]/fill[t];cash[i]=net*target[10]
        np.testing.assert_allclose((q*cl[t]).sum(1)+cash,nav[:,t+1],atol=2e-7)
    used=np.cumsum(actions,axis=1)-actions
    np.testing.assert_array_equal(before_quota,annual[:,None]-used)
    assert np.all(annual>=actions.sum(1)) and np.all(gains[actions]>=cost[actions]-1e-7)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,action=actions,tokens=tokens,remaining=before_quota,
                        state_weights=weights,target_weights=targets,nav=nav,opportunity_cost=cost,gain_on_fill=gains)
    os.replace(tmp,dest)

def build(split):
    setup(split)
    if split in ('train','pretrain') and not calibration.exists():calibrate()
    with ProcessPoolExecutor(int(os.environ.get('JOBS','10')),mp_context=get_context('fork')) as ex:
        for i,_ in enumerate(ex.map(generate,range(len(src['day'])))):
            if (i+1)%100==0:print(split,i+1,'/',len(src['day']),flush=True)
    arrays={}; codes={};n=len(profiles); index=np.full((n,78),-1,int);seen=np.zeros(n,bool)
    for file in sorted((folder/'parts').glob('*.npz')):
        with np.load(file) as f:
            ids=f['ids'];assert not seen[ids].any();seen[ids]=True
            for k in f.files:
                if k in ('ids','tokens'):continue
                v=f[k]
                if k not in arrays:arrays[k]=np.empty((n,*v.shape[1:]),v.dtype)
                arrays[k][ids]=v
            for (i,t),tok in zip(np.argwhere(f['action']), f['tokens'][f['action']]):
                key=tuple(tok[tok>=0].tolist());index[ids[i],t]=codes.setdefault(key,len(codes))
    assert seen.all() and np.array_equal(index>=0,arrays['action'])
    annual=np.array([p['annual_leg_budget'] for p in profiles])
    frac=[]
    for rec in profiles:
        date=np.datetime64(rec['start']);yr=date.astype('datetime64[Y]')
        frac.append((date-yr.astype('datetime64[D]')).astype(int)/((yr+1).astype('datetime64[D]')-yr.astype('datetime64[D]')).astype(int))
    arrays.update({k:src[k] for k in ('day','group','pool','initial','windows','horizon')})
    arrays.update(portfolio_code=index,annual=annual,year_fraction=np.array(frac,'f4'))
    shutil.copyfile(SRC/'data'/split/'accounts.jsonl',folder/'accounts.jsonl')
    (folder/'portfolio_codebook.json').write_text(json.dumps(list(codes)))
    np.savez_compressed(folder/'trajectories.tmp.npz',**arrays)
    os.replace(folder/'trajectories.tmp.npz',folder/'trajectories.npz')
    act=arrays['action']; old=src['action']; eligible=arrays['remaining']>0
    stats=dict(accounts=n,decisions=act.size,trade=int(act.sum()),old_trade=int(old.sum()),hold=int((~act).sum()),
               eligible=int(eligible.sum()),zero_annual=int((annual==0).sum()),active_accounts=int(act.any(1).sum()),
               violations=int((act.sum(1)>annual).sum()),net=float(arrays['nav'][:,-1].mean()-1),
               frequency_bins={})
    for bin_name in sorted({p['annual_frequency_bin'] for p in profiles}):
        mask=np.array([r['annual_frequency_bin']==bin_name for r in profiles])
        stats['frequency_bins'][bin_name]=dict(accounts=int(mask.sum()),trade=int(act[mask].sum()),eligible=int(eligible[mask].sum()))
    (folder/'audit.json').write_text(json.dumps(stats,indent=2));print(split,stats,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:build(split)
