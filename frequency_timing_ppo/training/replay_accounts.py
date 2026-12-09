"""Whole-account continuous replay of the locked PPO policy, with a five-session observation clock."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from locations import RELEASE, DATA_ROOT as PROJECT, RUN
from _policy import ProposalModel, Stream, Gate, proposal, tensor
from ledger import TargetLedger as Ledger, RULE, market_day
OUT = RUN/'backtest'
DATA = PROJECT/'retail_backtest_1000_20260101_20261031'
CACHE = PROJECT/'retail_sft_p52_20261201/gate_v2/multicomponent/account_open_v1/ar_generator/replay_market.npy'
HOLD, EXECUTED, FREQUENCY_BLOCKED, NO_FILL = range(4)

@torch.inference_mode()
def main(first, last):
    torch.set_num_threads(1)
    start=time.monotonic()
    out=OUT/f'part_{first:04}_{last:04}'
    out.mkdir(exist_ok=True)
    mark=out/'complete.json'
    if mark.exists(): raise FileExistsError(mark)
    ck=RELEASE/'timing.pt'
    sha=hashlib.sha256(ck.read_bytes()).hexdigest()
    selection=json.loads((RELEASE/'results/selection.json').read_text())
    version=json.loads((RELEASE/'version.json').read_text())
    assert sha == version['timing_sha256']
    SFT_SHA=version['sft_sha256']
    assert hashlib.sha256((RELEASE/'sft.pt').read_bytes()).hexdigest()==SFT_SHA
    state=torch.load(ck, map_location='cuda', weights_only=True)
    assert state['parent_lock']==SFT_SHA and state['epoch']==selection['research_epoch']
    parent=ProposalModel();head=Gate('learned').cuda().eval();head.load_state_dict(state['head'])
    users=[json.loads(x) for x in (DATA/'accounts.jsonl').read_text().splitlines()][first:last]
    ids=np.array([u['id'] for u in users]);n=len(ids)
    with np.load(DATA/'market.npz') as f: p=dict(f)
    with np.load(DATA/'decision_grid.npz') as f:
        assert np.array_equal(ids,f['account_ids'][first:last])
        hold=f['hold_nav'][:,first:last]
        times=f['times']
    days=len(p['dates'])-1;slots=78
    assert days==209 and len(times)==days*slots
    np.testing.assert_array_equal(times,(p['opening'][1:,None]+np.arange(slots)*300).ravel())
    syms=p['symbols'].tolist()
    pool=np.array([[syms.index(x) for x in u['pool']] for u in users])
    nav0=np.array([u['initial_nav'] for u in users])
    def field(name):return np.array([u[name] for u in users])
    split=SimpleNamespace(pool=pool,days=np.ones(n,int),dd=field('max_drawdown'),annual=field('annual_leg_budget'),
                          phase=field('frequency_phase'),h=np.full(n,days),z={'initial':field('initial_weights')})
    led=Ledger(SimpleNamespace(panel=p),split,np.arange(n))
    np.testing.assert_allclose(led.q*nav0[:,None],field('initial_shares'),rtol=1e-8,atol=1e-8)
    led.q0=field('initial_shares')/nav0[:,None];led.q=led.q0.copy()
    led.c0=field('initial_cash')/nav0;led.cash=led.c0.copy()
    fr=np.load(CACHE,mmap_mode='r');assert fr.shape==(days,slots,len(syms),48)
    batches=[np.arange(i,i+10).clip(max=len(syms)-1) for i in range(0,len(syms),10)]
    stream=Stream(parent.base,n)
    fees=np.zeros(n);totals=np.zeros((n,4),int);dd_reconcile=0.
    ff=np.arange(n)
    for d in range(days):
        panels=np.concatenate([market_day(p,d+1,cols) for cols in batches],axis=1)[:,:len(syms)].astype('f4')
        day_m=np.concatenate([np.arcsinh(panels),fr[d]],axis=2)
        feats=tensor(np.ascontiguousarray(day_m[:,pool]))
        day_codes=np.zeros((slots,n,3),dtype='i8');outcomes=np.zeros((slots,n),dtype='u1')
        navs=np.empty((slots,n),dtype='f8');repeated=np.zeros((slots,n),bool)
        for slot in range(slots):
            t=d*slots+slot
            w,g,remaining=led.observe(t)
            g[:,9]=((d%5)*slots+slot)/(5*slots)
            g[:,10]=1.
            x,valid,key,target=proposal(parent,stream,feats[slot],day_m[slot,pool],w,g,t,led)
            go=valid & (head(tensor(x)).cpu().numpy()>=0)
            key=np.where(go[:,None],key,0)
            px=p['fill'][d+1,slot,pool]
            q_before=led.q.copy()
            post,repeat,effective,blocked,executed=led.apply_decision(t,go,target,np.ones_like(go))
            repeated[slot]=repeat
            can=effective & ~blocked
            fees+=(np.abs(led.q-q_before)*px).sum(1)*.0005
            status=np.where(blocked,FREQUENCY_BLOCKED,np.where(executed,EXECUTED,np.where(effective,NO_FILL,HOLD)))
            assert not blocked.any() and np.all(~executed | can)
            assert np.array_equal(key[:,0]!=0,go)
            assert np.isfinite(post).all() and post.min()>=0 and abs(post.sum(axis=1)-1).max()<3e-6
            dd_reconcile=max(dd_reconcile,float(abs(led.hnav*nav0-hold[t]).max()))
            stream.append(tensor(executed),tensor(np.where(executed[:,None],key,0)),tensor(post.astype('f4')))
            day_codes[slot]=key;outcomes[slot]=status;navs[slot]=led.nav*nav0
            totals[ff,status]+=1
        assert dd_reconcile<2e-6
        # End-of-session weights are marked to close, separate from the decision's target.
        v=np.column_stack([led.q*p['bars'][d+1,-1,:,3][pool],led.cash]);end_w=v/v.sum(axis=1,keepdims=True)
        tmp=out/f'day_{d+1:03}.temp.npz';dest=out/f'day_{d+1:03}.npz'
        np.savez_compressed(tmp,code=day_codes,outcome=outcomes,same_target_hold=repeated,nav=navs,end_weights=end_w)
        tmp.replace(dest)
        if d==0 or (d+1)%10==0 or d+1==days:
            print(f'{d+1}/{days} {p["dates"][d+1]}   已调仓 {led.trades.sum()}   用时 {time.monotonic()-start:.1f}s',flush=True)
    assert np.isfinite(navs).all() and np.allclose(led.nav,v.sum(axis=1))
    np.testing.assert_array_equal(totals[:,EXECUTED],led.trades)
    np.savez_compressed(out/'accounts.npz',ids=ids,net=led.nav-1,hold=led.hnav-1,mdd=led.mdd,hold_mdd=led.hdd,
        fees_usd=fees*nav0,legs=led.legs,rebalances=led.trades,budget=led.annual,ddlim=led.ddlim,
        totals=totals,final_weights=end_w,pools=np.array([u['pool'] for u in users]),capital=nav0)
    mark.write_text(json.dumps(dict(quota_enforced=False, sft_sha256=SFT_SHA, epoch=selection["research_epoch"], execution_rule=RULE,accounts=n,days=days,decision_points=days*slots*n,model_sha256=sha,
          max_hold_nav_error_usd=dd_reconcile,seconds=time.monotonic()-start),indent=2))
if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('start',type=int);args.add_argument('end',type=int)
    a=args.parse_args();main(a.start,a.end)
