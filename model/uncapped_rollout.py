"""Batched five-minute replay; all future prices enter after selecting a portfolio."""
import json
from functools import lru_cache
import numpy as np
import torch
from paths import DATA
from dataset import post_fee,quota,reward
from prepare import features,market_day,remap
from ledger import drift,mark
from networks import tensor


class Scenarios:
    def __init__(self,split,panel):
        self.panel=panel
        folder=DATA/'output'/'rl'/split
        self.profiles=[json.loads(line) for line in (folder/'accounts.jsonl').read_text().splitlines()]
        self.z=dict(np.load(folder/'trajectories.npz'))
        self.group=self.z['group']
        self.horizon=self.z['horizon'][self.group]
        get=lambda field:np.array([p[field] for p in self.profiles])
        self.budget=get('max_drawdown');self.annual=get('annual_leg_budget')
        self.phase=get('frequency_phase')
        self.design=np.ones(len(self.group))
        if split=='train':
            import csv
            with (folder/'sampling.csv').open() as f: sampling={r['id']:r for r in csv.DictReader(f)}
            self.design=np.array([float(sampling[p['id']]['sample_probability'])*len(self.group) for p in self.profiles])
            assert np.isclose(self.design.mean(),1.)

    @lru_cache(maxsize=256)
    def market(self,group,offset):
        return market_day(self.panel,self.z['day'][group]+offset,self.z['pool'][group]).astype('f4')


@torch.no_grad()
def rollout(data,ids,actor,proposer,training,trace=False):
    z=data.z;panel=data.panel;g=data.group[ids];h=int(data.horizon[ids[0]])
    assert np.all(data.horizon[ids]==h)
    group,inv=np.unique(g,return_inverse=True)
    pools=z['pool'][g];date=z['day'][g];w=z['initial'][ids].astype(float).copy();hw=w.copy()
    n=len(ids);nav=np.ones(n);peak=nav.copy();mdd=np.zeros(n);hn=nav.copy();hp=nav.copy();hd=mdd.copy()
    known_peak=nav.copy();known_dd=mdd.copy()
    budget=data.budget[ids];annual=data.annual[ids];phase=data.phase[ids]
    legs=np.zeros(n,int);signals=legs.copy();actual=legs.copy();overhalf=legs.copy()
    last=np.full((n,8),-1000);hist=np.zeros((n,8,3),'i8');memw=np.zeros((n,8,11),'f4')
    prev_utility=np.zeros(n);buf={};traces=[]
    for offset in range(h):
        d=date+offset
        market=np.stack([data.market(int(k),offset) for k in group])
        for j in range(78):
            t=offset*78+j
            prev=panel['bars'][(d if j else d-1)[:,None],j-1,pools,3].astype(float)
            obs_price=panel['delayed'][d[:,None],j-1,pools] if j else prev
            visible,v=drift(w,obs_price/prev)
            visible_nav=nav*v
            visible_peak=np.maximum(peak if j==0 else known_peak,visible_nav)
            dd_now=1-visible_nav/visible_peak
            obs_dd=np.maximum(mdd if j==0 else known_dd,dd_now)
            allow=quota(annual,t/78,phase)
            preference=np.column_stack([budget,dd_now,obs_dd,np.log1p(annual)/7,np.log1p(legs)/5,
                       np.log1p(allow)/5,np.arcsinh(allow-legs)/5,phase,np.full(n,(h*78-t)/(78*5))]).astype('f4')
            x,mem,rank=features(visible,market[inv,j],t,hist,last);perm=np.argsort(rank,axis=1)
            mw=np.take_along_axis(memw*((t-last)<=64)[:,:,None],perm[:,None,:],axis=2)
            bg,bs,keys,weights=proposer.options(x,mem,mw)
            obs=tensor(np.column_stack([x,preference]))
            lp,value,gate=actor(obs,weights,bg,bs)
            action=(torch.multinomial(lp.exp(),1).squeeze(1) if training else
                    torch.where(gate>=0,lp[:,1:].argmax(1)+1,0))
            idx=torch.arange(n,device=action.device)
            picked=(action-1).clamp_min(0)
            # Fetch action and decoded targets once per step; the actor never reads fill or close before sampling.
            a=action.cpu().numpy();go=a>0;ix=np.flatnonzero(go)
            target=weights[idx,picked].cpu().numpy().astype(float)
            code=keys[idx,picked].cpu().numpy()
            fill=panel['fill'][d[:,None],j,pools].astype(float)
            close=panel['bars'][d[:,None],j,pools,3].astype(float)
            w,v=drift(w,fill/prev);nav*=v;mark(nav,peak,mdd)
            hw,v=drift(hw,fill/prev);hn*=v;mark(hn,hp,hd)
            if len(ix):
                vals=np.take_along_axis(target[ix],rank[ix],axis=1);vals/=vals.sum(1,keepdims=True)
                eff=post_fee(w[ix],vals)
                order=np.abs(eff[:,None]*vals[:,:10]-w[ix,:10])
                legs[ix]+=(order>1e-8).sum(1);actual[ix]+=order.sum(1)>1e-8
                signals[ix]+=1;overhalf[ix]+=vals[:,:10].max(1)>.5+1e-12
                w[ix]=vals;nav[ix]*=eff
                original=remap(code[ix,None,:],perm[ix])[:,0]
                hist[ix,1:]=hist[ix,:-1];hist[ix,0]=original
                memw[ix,1:]=memw[ix,:-1];memw[ix,0]=vals
                last[ix,1:]=last[ix,:-1];last[ix,0]=t
            if trace:
                traces.append((hist[0,0].copy() if go[0] else None))
            known_peak=peak.copy();known_dd=mdd.copy()
            w,v=drift(w,close/fill);nav*=v;mark(nav,peak,mdd)
            hw,v=drift(hw,close/fill);hn*=v;mark(hn,hp,hd)
            allowed=quota(annual,(t+1)/78,phase)
            utility=reward(nav-1,hn-1,mdd,budget,legs,allowed)
            if training:
                transition=dict(obs=obs,w=weights,bg=bg,bs=bs,a=action,old=lp[idx,action],v=value,
                                r=tensor(((utility-prev_utility)*100).astype('f4')))
                for k,vv in transition.items():buf.setdefault(k,[]).append(vv)
            prev_utility=utility
    np.testing.assert_allclose(hn-1,z['metrics'][ids,0],atol=1e-6)
    summary=np.column_stack([nav-1,hn-1,mdd,utility,reward(hn-1,hn-1,hd,budget,0,allowed),
                             legs,allowed,legs>allowed,mdd>budget,signals,actual,overhalf,np.full(n,h)])
    return {k:torch.stack(v) for k,v in buf.items()},summary,traces
