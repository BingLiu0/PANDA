"""Run locked policy A on the prepared 100-account continuous replay (server checkout)."""
import csv
import gzip
import json
import os
import sys
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from envs import OLD, fit
from extras import Policy
from networks import decode_keys
from prepare import market_day
from dataset import post_fee

PROJECT = Path(os.environ.get("PANDA_PROJECT", HERE.parents[4]))
DATA = PROJECT / "retail_backtest_100_20260101_20261031"
CACHE = PROJECT / "retail_sft_p52_20261201/gate_v2/multicomponent/account_open_v1/ar_generator/replay_market.npy"
NY = ZoneInfo("America/New_York")


def gpu(x, dtype=None):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


class Stream:
    def __init__(self, policy, n):
        self.policy = policy
        self.nets = [policy.front.native, policy.front.second]
        self.no_action = gpu(np.zeros((n, 1), dtype=np.int64))
        self.no_code = gpu(np.zeros((n, 1, 3), dtype=np.int64))
        self.no_weight = gpu(np.zeros((n, 1, 11), dtype=np.float32))
        self.last = self.no_weight
        self.memory = [net.token(self.no_action+2, self.no_code, self.no_weight) for net in self.nets]
        self.ages = [torch.arange(i-1,-1,-1,device="cuda")[None] for i in range(1,65)]

    def predict(self, market, w, slot):
        m, w = market[:, None], w[:, None]
        age = self.ages[self.memory[0].shape[1]-1]
        phase = torch.full_like(w[...,0],slot/78.)
        with ExitStack() as stack:
            for net, feat, memory in zip(self.nets, [m, F.pad(m[...,:11],(0,m.shape[-1]-11))], self.memory):
                ctx = net.context(feat,w,self.last,memory,age,phase)
                stack.enter_context(patch.object(net,'sequence',return_value=ctx))
            score, go, key = self.policy.predict((m,w,self.no_action,self.no_code,self.no_weight))
        return score[:,0], go[:,0], key[:,0]

    def append(self,a,k,y):
        self.last = y[:,None]
        for i, net in enumerate(self.nets):
            token = net.token(a.long()[:,None],k[:,None],self.last)
            self.memory[i] = torch.cat([self.memory[i][:,-63:],token],dim=1)


def main(policy_factory=Policy, output_dir=HERE, code_dtype='i4', set_grid=None):
    start = time.monotonic()
    torch.set_num_threads(1)
    p = dict(np.load(DATA/'market.npz'))
    ref = dict(np.load(DATA/'decision_grid.npz'))
    users = [json.loads(v) for v in (DATA/'accounts.jsonl').read_text().splitlines()]
    ids = [v['id'] for v in users]
    symbols = p['symbols'].tolist()
    pool = np.array([[symbols.index(s) for s in v['pool']] for v in users])
    n = len(ids)
    days = len(p['dates'])-1
    T = days*78
    assert (n, days) == (100,209) and ref['account_ids'].tolist()==ids
    expected=(p['opening'][1:,None]+np.arange(78)*300).ravel()
    np.testing.assert_array_equal(expected,ref['times'])
    fr = np.load(CACHE,mmap_mode='r')
    assert fr.shape==(days,78,len(symbols),48) and np.isfinite(fr).all()
    policy = policy_factory('A')
    selected = json.loads((OLD/'trajectory/selection.json').read_text())
    assert selected['sha256']==policy.old.plan['sha256']
    stream=Stream(policy,n)
    q0=np.array([v['initial_shares'] for v in users],dtype=float)
    c0=np.array([v['initial_cash'] for v in users],dtype=float)
    initial=np.array([v['initial_nav'] for v in users],dtype=float)
    q,cash=q0.copy(),c0.copy()
    peak,hpeak=initial.copy(),initial.copy()
    dd,hdd=np.zeros(n),np.zeros(n)
    np.testing.assert_allclose(cash+(q*p['bars'][0,-1,:,3][pool]).sum(1),initial,rtol=1e-10)
    action=np.zeros((T,n),bool); real=action.copy()
    codes=np.zeros((T,n,3),dtype=code_dtype); scores=np.empty((T,n),dtype='f4')
    weights=np.empty((T,n,11),dtype='f4'); nav_grid=np.empty((T,n),dtype='f8')
    cost=np.zeros(n); legs=np.zeros(n,int)
    parity=[]; recent=[]; cache={}
    fields=['account','decision_ny','fill_ny','symbol','side','shares_delta','price_usd','fee_usd']
    batches=[np.arange(i,i+10).clip(max=len(symbols)-1) for i in range(0,len(symbols),10)]
    print('start',selected['checkpoint'],selected['sha256'],n,days,flush=True)
    with gzip.open(output_dir/'fills.partial.csv.gz','wt') as f:
        writer=csv.writer(f);writer.writerow(fields)
        for day in range(1,days+1):
            raw=np.concatenate([market_day(p,day,cols) for cols in batches],axis=1)[:,:len(symbols)].astype('f4')
            market=np.concatenate([np.arcsinh(raw),fr[day-1]],axis=-1)
            features=gpu(market[:,pool].transpose(1,0,2,3))
            for t in range(78):
                idx=(day-1)*78+t
                visible=(p['bars'][day-1,-1,:,3] if t==0 else p['delayed'][day,t-1])[pool]
                val=np.column_stack([q*visible,cash])
                w=gpu(val/val.sum(1,keepdims=True),torch.float32)
                if set_grid is not None:
                    set_grid(policy,idx,n)
                s,a,k=stream.predict(features[:,t],w,t)
                if idx in (0,1,8,63,64,77,79,155):
                    if recent: hist=tuple(torch.stack(x,1) for x in zip(*recent))
                    else: hist=(stream.no_action[:,:0],stream.no_code[:,:0],stream.no_weight[:,:0])
                    ss,aa,kk=policy.one(features[:,t],w,hist,t)
                    torch.testing.assert_close(s,ss,atol=3e-4,rtol=3e-4)
                    assert torch.equal(a,aa) and torch.equal(k,kk)
                    parity.append(idx)
                if t==0 and day>1:
                    assert stream.memory[0].shape[1]==64
                scores[idx]=s.cpu().numpy(); signal=a.cpu().numpy(); key=k.cpu().numpy()
                assert np.isfinite(scores[idx]).all() and not key[~signal].any()
                action[idx]=signal;codes[idx]=key
                fill=p['fill'][day,t][pool].astype(float)
                close=p['bars'][day,t,:,3][pool].astype(float)
                stocks=q*fill; nav=cash+stocks.sum(1); hpre=c0+(q0*fill).sum(1)
                peak=np.maximum(peak,nav);dd=np.maximum(dd,1-nav/peak)
                hpeak=np.maximum(hpeak,hpre);hdd=np.maximum(hdd,1-hpre/hpeak)
                pre=np.column_stack([stocks,cash])/nav[:,None]
                post=pre.copy()
                if signal.any():
                    unique,inv=np.unique(key[signal],axis=0,return_inverse=True)
                    missing=[tuple(r) for r in unique if tuple(r) not in cache]
                    if missing:
                        decoded=decode_keys(np.array(missing)).astype(float)
                        assert np.isfinite(decoded).all() and decoded.min()>=0
                        np.testing.assert_allclose(decoded.sum(1),1,atol=2e-6)
                        for code,target in zip(missing,decoded/decoded.sum(1,keepdims=True)):
                            cache[code]=target
                    target=np.stack([cache[tuple(r)] for r in unique])[inv.reshape(-1)]
                    frac=post_fee(pre[signal],target)
                    next_nav=nav[signal]*frac
                    desired=target[:,:-1]*next_nav[:,None]
                    delta=desired-stocks[signal]
                    changed=np.abs(delta).sum(1)>1e-8*nav[signal]
                    si=np.flatnonzero(signal)[changed]
                    if len(si):
                        post[si]=target[changed];real[idx,si]=True
                        diff=delta[changed];fees=.0005*np.abs(diff)
                        np.testing.assert_allclose(nav[si]-next_nav[changed],fees.sum(1),atol=1e-7,rtol=1e-7)
                        cost[si]+=fees.sum(1)
                        q[si]=desired[changed]/fill[si]
                        cash[si]=target[changed,-1]*next_nav[changed]
                        active=np.abs(diff)>1e-9
                        legs[si]+=active.sum(1)
                        stamp=int(expected[idx])
                        dtime=datetime.fromtimestamp(stamp,NY).isoformat()
                        ftime=datetime.fromtimestamp(stamp+60,NY).isoformat()
                        for j,col in zip(*np.nonzero(active)):
                            i=si[j];amount=diff[j,col]
                            writer.writerow([ids[i],dtime,ftime,symbols[pool[i,col]],'BUY' if amount>0 else 'SELL',
                                             amount/fill[i,col],fill[i,col],fees[j,col]])
                weights[idx]=post
                wt=gpu(post,torch.float32);stream.append(a,k,wt)
                if idx<155:recent=(recent+[(a.long(),k,wt)])[-64:]
                end=cash+(q*close).sum(1);hend=c0+(q0*close).sum(1)
                peak=np.maximum(peak,end);dd=np.maximum(dd,1-end/peak)
                hpeak=np.maximum(hpeak,hend);hdd=np.maximum(hdd,1-hend/hpeak)
                np.testing.assert_allclose(hend,ref['hold_nav'][idx],atol=1e-6,rtol=0)
                nav_grid[idx]=end
            if day in (1,2) or day%10==0 or day==days:
                print(f'{day}/{days} {p["dates"][day]} elapsed={time.monotonic()-start:.1f}s signals={int(action[:idx+1].sum())} actual={int(real[:idx+1].sum())}',flush=True)
    assert np.isfinite(nav_grid).all() and (nav_grid>0).all() and np.all(peak>=initial)
    os.replace(output_dir/'fills.partial.csv.gz',output_dir/'fills.csv.gz')
    np.savez_compressed(output_dir/'decisions.partial.npz',times=expected,ids=ids,pools=np.array([u['pool'] for u in users]),
        score=scores,trade=action,executed=real,key=codes,post=weights,nav=nav_grid,mdd=dd,hold_mdd=hdd,fees=cost,legs=legs)
    os.replace(output_dir/'decisions.partial.npz',output_dir/'decisions.npz')
    audit=dict(arm='A',sha256=selected['sha256'],checkpoint=selected['checkpoint'],selection_epoch=selected['epoch'],
               threshold=policy.old.plan['policy']['threshold'],size_bias=policy.old.plan['policy']['bias'],beta=policy.old.plan['beta'],
               accounts=n,days=days,points=T*n,parity_steps=parity,carry_overnights=days-1,seconds=time.monotonic()-start)
    (output_dir/'run.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('DONE',audit,flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main()
