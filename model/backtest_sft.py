"""Continuous SFT replay against buy-and-hold and the simulated account trajectory."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from fast_hybrid import LiveHybrid
from networks import decode_keys
from prepare import market_day,features,remap
from dataset import post_fee


def main(directory, folder):
    agent=LiveHybrid("new")
    panel=dict(np.load(directory/'market.npz'));grid=np.load(directory/'decision_grid.npz')
    profiles=[json.loads(line) for line in (directory/'accounts.jsonl').read_text().splitlines()]
    symbols=list(panel['symbols']);pools=np.array([[symbols.index(s) for s in p['pool']] for p in profiles])
    rows=np.arange(len(profiles));N=len(rows);initial=np.array([p['initial_nav'] for p in profiles])
    nav=initial.copy();w=np.array([p['initial_weights'] for p in profiles]);hw=w.copy();hn=nav.copy()
    hist=np.zeros((N,8,3),'i8');memw=np.zeros((N,8,11),'f4');last=np.full((N,8),-1000)
    peak=nav.copy();mdd=np.zeros(N);trades=np.zeros(N,int);fills=trades.copy()
    cost=np.zeros(N);turn=np.zeros(N);daily=[];exposure=[];nsteps=0;events=[]
    @lru_cache(maxsize=100000)
    def decode(key):
        return decode_keys(np.array([key],'i8'))[0].astype(float)
    for day in range(1,len(panel['dates'])):
        market=np.stack([market_day(panel,day,p) for p in pools])
        for slot in range(78):
            t=nsteps;prev=panel['bars'][day-1,-1,:,3] if slot==0 else panel['bars'][day,slot-1,:,3]
            ob=prev if slot==0 else panel['delayed'][day,slot-1]
            fill=panel['fill'][day,slot];close=panel['bars'][day,slot,:,3]
            def ratio(a,b):return np.column_stack([(a[pools].astype(float)/b[pools]),np.ones(N)])
            def drift(v,r):
                v=v*r;gain=v.sum(1);return v/gain[:,None],gain
            visible,_=drift(w,ratio(ob,prev))
            x,mem,rank=features(visible,market[:,slot],t,hist,last)
            perm=np.argsort(rank,axis=1)
            usemem=memw*((t-last)<=64)[:,:,None]
            ranked_weights=np.take_along_axis(usemem,perm[:,None,:],axis=2)
            go,choice=agent.predict(x,mem,ranked_weights)
            pre,f=drift(w,ratio(fill,prev));nav*=f
            peak=np.maximum(peak,nav);mdd=np.maximum(mdd,1-nav/peak)
            if go.any():
                weights=np.stack([decode(tuple(k)).copy() for k in choice[go]])
                weights=np.take_along_axis(weights,rank[go],axis=1)
                weights/=weights.sum(1,keepdims=True)
                eff=post_fee(pre[go],weights)
                order=np.abs(eff[:,None]*weights[:,:-1]-pre[go,:-1]).sum(1)
                turn[go]+=order;cost[go]+=nav[go]*(1-eff);fills[go]+=order>1e-8;trades[go]+=1
                nav[go]*=eff;pre[go]=weights
                original=remap(choice[go,None,:],perm[go])[:,0]
                events.append(np.column_stack([np.full(len(original),t),rows[go],original,(order>1e-8).astype(int)]))
                hist[go,1:]=hist[go,:-1];hist[go,0]=original
                memw[go,1:]=memw[go,:-1];memw[go,0]=weights
                last[go,1:]=last[go,:-1];last[go,0]=t
            w,f=drift(pre,ratio(close,fill));nav*=f
            peak=np.maximum(peak,nav);mdd=np.maximum(mdd,1-nav/peak)
            hw,f=drift(hw,ratio(close,prev));hn*=f;nsteps+=1
        daily.append(nav.copy());exposure.append(w[:,-1].copy())
    ref_h=grid['hold_nav'][-1];ref_u=grid['user_nav'][-1];np.testing.assert_allclose(hn,ref_h,rtol=2e-6)
    perf=nav/initial-1;hold=ref_h/initial-1;user=ref_u/initial-1
    out=dict(accounts=N,days=len(daily),decisions=nsteps*N,mean_net_return=float(perf.mean()),median_net_return=float(np.median(perf)),
             mean_hold_return=float(hold.mean()),mean_user_return=float(user.mean()),mean_excess_hold=float((perf-hold).mean()),
             mean_excess_user=float((perf-user).mean()),beat_hold=int((perf>hold+1e-9).sum()),mean_mdd=float(mdd.mean()),trade=int(trades.sum()),fills=int(fills.sum()),
             mean_fee_over_initial=float(np.mean(cost/initial)),mean_daily_close_cash=float(np.mean(exposure)))
    folder.mkdir(parents=True,exist_ok=True)
    event=np.vstack(events) if events else np.zeros((0,6),'i8')
    np.savez_compressed(folder/'decisions.npz',step=event[:,0],account=event[:,1],pool_code=event[:,2:5],executed=event[:,5].astype(bool))
    digits=event[:,2,None]//(12**np.arange(11))%12
    n=(digits>0).sum(1);done=event[:,5].astype(bool)
    out['executed_targets']=dict(cash=int(((n==1)&(digits[:,0]==11)&done).sum()),single_stock=int(((n==1)&(digits[:,0]!=11)&done).sum()),two=int(((n==2)&done).sum()),three_plus=int(((n>=3)&done).sum()))
    assert sum(out['executed_targets'].values())==out['fills']
    with (folder/'accounts.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['account','net_return','hold_return','user_return','max_drawdown','trade_signals','rebalances','gross_traded_over_nav','fees'])
        writer.writerows(zip([p['id'] for p in profiles],perf,hold,user,mdd,trades,fills,turn,cost))
    np.savez_compressed(folder/'daily_replay.npz',nav=np.array(daily),cash_weight=np.array(exposure),dates=panel['dates'][1:])
    (folder/'backtest.json').write_text(json.dumps(out,indent=2));print(out,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.input, args.out)
