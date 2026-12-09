"""Private scenario readers and event-counting simulator used for paired PPO rollouts."""
import json
from functools import lru_cache
from typing import NamedTuple
import numpy as np
from locations import DATA_ROOT as PROJECT
from _policy import same_target
from prepare import market_day
from dataset import post_fee, quota

class Market:
    def __init__(self):
        self.panel=dict(np.load(PROJECT/'retail_sim_sft_rl_return_20261201/market/panel.npz'))
        cache=PROJECT/'rl_readiness_latest_sft_20261203/rl_market'
        self.lookup=np.load(cache/'lookup.npy',mmap_mode='r')
        self.bank=np.load(cache/'features.npy',mmap_mode='r')

    @lru_cache(maxsize=256)
    def day(self,day,pool):
        pool=np.asarray(pool)
        slots=day*78+np.maximum(-1,np.arange(78)-2)
        ix=self.lookup[slots[:,None],pool]
        assert ix.min()>=0
        features=np.concatenate([np.arcsinh(market_day(self.panel,day,pool)),self.bank[ix]],axis=-1).astype('f4')
        assert np.isfinite(features).all()
        return features


class Split:
    def __init__(self,name):
        folder = PROJECT / 'retail_sim_sft_rl_return_20261201/output/rl' / name
        self.ps = [json.loads(line) for line in (folder/'accounts.jsonl').read_text().splitlines()]
        with np.load(folder/'trajectories.npz') as z: self.z = dict(z)
        z=self.z;grp=z['group']
        self.days=z['day'][grp];self.pool=z['pool'][grp];self.h=z['horizon'][grp]
        self.dd=np.array([p['max_drawdown'] for p in self.ps])
        # In the reference simulator a user can fill at most one stock per decision.
        # Read the normalized event budget, audited against the original profiles.
        with (PROJECT/'conditional_ppo_10epochs_20261203/profiles'/f'{name}.jsonl').open() as f:
            event_profiles=[json.loads(line) for line in f]
        assert [p['id'] for p in event_profiles]==[p['id'] for p in self.ps]
        self.annual=np.array([p['annual_rebalance_budget'] for p in event_profiles])
        self.phase=np.array([p['frequency_phase'] for p in self.ps])
        self.limit=quota(self.annual,self.h,self.phase)
        np.testing.assert_array_equal(self.limit,z['metrics'][:,4])


class Ledger:
    def __init__(self,market,split,ix):
        self.m=market.panel;self.pool=split.pool[ix];self.day=split.days[ix]
        self.ddlim=split.dd[ix];self.annual=split.annual[ix];self.phase=split.phase[ix]
        self.h=split.h[ix];n=len(ix);w=split.z['initial'][ix]
        close=self.m['bars'][(self.day-1)[:,None],-1,self.pool,3].astype(float)
        self.q=w[:,:10]/close;self.cash=w[:,-1].copy();self.q0=self.q.copy();self.c0=self.cash.copy()
        self.peak=np.ones(n);self.mdd=np.zeros(n);self.hpeak=self.peak.copy();self.hdd=self.mdd.copy()
        self.prepeak=self.peak.copy();self.predd=self.mdd.copy();self.legs=np.zeros(n,int)
        self.nav=np.ones(n);self.hnav=np.ones(n);self.trades=np.zeros(n,int)

    def observe(self,t):
        d,j=divmod(t,78);day=(self.day+d)[:,None]
        px=self.m['bars'][day-1,-1,self.pool,3] if j==0 else self.m['delayed'][day,j-1,self.pool]
        v=np.column_stack([self.q*px,self.cash]);nv=v.sum(1)
        peak=np.maximum(self.peak if j==0 else self.prepeak,nv)
        cur=1-nv/peak
        seen=np.maximum(self.mdd if j==0 else self.predd,cur)
        allowed=quota(self.annual,(t+1)/78,self.phase);remaining=allowed-self.trades
        w=v/nv[:,None]
        g=np.column_stack([self.ddlim*4,seen*4,cur*4,(self.ddlim-seen)*4,
             np.log1p(self.annual)/7,np.clip(remaining,-20,20)/5,np.log1p(self.trades)/5,
             self.phase,np.full_like(nv,j/78),t/(self.h*78),self.h/5,w[:,-1],w[:,:10].max(1),np.log(nv)])
        return w,g,remaining

    def step(self,t,active,target):
        d,j=divmod(t,78);day=(self.day+d)[:,None]
        px=self.m['fill'][day,j,self.pool].astype(float);end=self.m['bars'][day,j,self.pool,3].astype(float)
        val=np.column_stack([self.q*px,self.cash]);before=val.sum(1);pre=val/before[:,None]
        self.peak=np.maximum(self.peak,before);self.mdd=np.maximum(self.mdd,1-before/self.peak)
        self.prepeak=self.peak.copy();self.predd=self.mdd.copy()
        hb=self.c0+(self.q0*px).sum(1);self.hpeak=np.maximum(self.hpeak,hb);self.hdd=np.maximum(self.hdd,1-hb/self.hpeak)
        post=pre.copy()
        if np.any(active):
            w=target[active];frac=post_fee(pre[active],w)
            deltas=np.abs(frac[:,None]*w[:,:10]-pre[active,:10])
            nl=(deltas>1e-8).sum(1)
            self.legs[active]+=nl
            self.trades[active]+=(nl>0)
            filled=np.flatnonzero(active)[nl>0]
            filled_weights=w[nl>0]
            post[filled]=filled_weights
            nav=before[filled]*frac[nl>0]
            self.q[filled]=nav[:,None]*filled_weights[:,:10]/px[filled]
            self.cash[filled]=nav*filled_weights[:,-1]
        self.nav=self.cash+(self.q*end).sum(1);self.hnav=self.c0+(self.q0*end).sum(1)
        self.peak=np.maximum(self.peak,self.nav);self.mdd=np.maximum(self.mdd,1-self.nav/self.peak)
        self.hpeak=np.maximum(self.hpeak,self.hnav);self.hdd=np.maximum(self.hdd,1-self.hnav/self.hpeak)
        return post


RULE = "last_filled_target_v1"

class Decision(NamedTuple):
    weights: np.ndarray
    repeat: np.ndarray
    trade: np.ndarray
    blocked: np.ndarray
    filled: np.ndarray

class TargetLedger(Ledger):
    def __init__(self, market, split, ix):
        super().__init__(market, split, ix)
        self.last_filled_target = np.full((len(ix), 11), np.nan)

    def apply_decision(self, t, proposed, target, available):
        repeat = proposed & same_target(self.last_filled_target, target)
        trade = proposed & ~repeat
        blocked = trade & ~available
        before = self.trades.copy()
        weights = super().step(t, trade & available, target)
        filled = self.trades > before
        self.last_filled_target[filled] = target[filled]
        return Decision(weights, repeat, trade, blocked, filled)
