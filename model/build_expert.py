"""Account-specific fee-aware expert, one causal self-financing trajectory per original account."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from paths import HERE,DATA
from scipy.optimize._highspy._core import _Highs,HighsModelStatus
from generate import CODEC, fixed_paths, projected_shapes
from dataset import FEE,post_fee


class Solver:
    def __init__(self,path):
        self.path=path
        self.h=h=_Highs()
        for name,value in [('output_flag',False),('threads',1),('presolve','off'),
                           ('solver','simplex'),('primal_feasibility_tolerance',1e-9),
                           ('dual_feasibility_tolerance',1e-9)]:
            h.setOptionValue(name,value)
        k=path.shape[1];self.k=k;self.dim=2*k
        cost=np.r_[-path[-1],np.zeros(k-1),1.]
        h.addCols(len(cost),cost,np.zeros_like(cost),np.full_like(cost,1e30),0,
                  np.zeros(len(cost)+1,np.int32),np.empty(0,np.int32),np.empty(0))
        self.add(np.r_[np.ones(k),np.full(k-1,FEE),0.],1.)
        for j in range(k-1):
            for sign in (1,-1):
                a=np.zeros(self.dim);a[j]=sign;a[k+j]=-1;self.add(a,0.)
    def add(self,a,rhs):
        ix=np.flatnonzero(a).astype(np.int32)
        self.h.addRow(-1e30,rhs,len(ix),ix,a[ix])
    def solve(self,before):
        h=self.h
        for j,val in enumerate(before[:-1]):
            h.changeRowBounds(1+2*j,-1e30,val);h.changeRowBounds(2+2*j,-1e30,-val)
        for _ in range(300):
            h.run()
            if h.getModelStatus()!=HighsModelStatus.kOptimal:raise ValueError(h.getModelStatus())
            x=np.asarray(h.getSolution().col_value)
            nav=np.r_[1,self.path@x[:self.k]]
            dd=np.maximum.accumulate(nav)-nav;t=int(dd.argmax())
            if dd[t]<=x[-1]+2e-8:
                w=x[:self.k].copy()
                if w.min() < -2e-8:raise ValueError('infeasible weight')
                w[w<=1e-10]=0.
                return w/w.sum()
            peak=int(nav[:t+1].argmax());a=np.zeros(self.dim);a[-1]=-1
            a[:self.k]=-self.path[t-1]
            if peak:a[:self.k]+=self.path[peak-1]
            self.add(a,0. if peak else -1.)
        raise ValueError('drawdown cuts failed to converge')


def drift(w,ratio):
    v=w*np.r_[ratio,1];gross=v.sum(-1)
    return v/gross[:,None],gross


def value(before,target,path):
    factor=post_fee(before,target)
    nav=factor[:,None]*(target@path.T)
    peak=np.maximum.accumulate(np.maximum(nav,1.),axis=1)
    return nav[:,-1]-1-(peak-nav).max(1),factor


def init(split):
    global source,panel,folder
    source=dict(np.load(DATA/'output/sft'/split/'trajectories.npz'))
    panel=dict(np.load(DATA/'market/panel.npz'))
    folder=HERE/'data'/split;folder.mkdir(parents=True,exist_ok=True)


def group(g):
    dest=folder/f'{g:04}.npz'
    if dest.exists():return g
    ids=np.flatnonzero(source['group']==g);w=source['initial'][ids].copy();size=len(ids)
    day=source['day'][g];pool=source['pool'][g]
    close=panel['bars'][day:day+2,:,:,3][:,:,pool].reshape(156,10).astype(float)
    past=panel['bars'][day-1,-32:,:,3][:,pool].astype(float)
    price=panel['fill'][day][:,pool].astype(float);delay=panel['delayed'][day][:,pool]
    paths=fixed_paths(close,price,panel['at_open'][day+1][:,pool].astype(float))
    old_tokens,old_decoded=projected_shapes(paths,np.vstack([past,close]))
    # Recompute the legacy candidate with the same positive-threshold rule as the new expert.
    from unittest.mock import patch
    original=CODEC.roundtrip_many
    def clean_legacy(rows):
        for row in rows:
            v=row['weights'].copy();v[v<=1e-12]=0.;row['weights']=v/v.sum()
        return original(rows)
    with patch.object(CODEC,'roundtrip_many',clean_legacy):
        legacy,legacy_w=projected_shapes(paths,np.vstack([past,close]))
    actions=np.zeros((size,78),bool);tokens=np.full((size,78,12),-1,np.int32)
    states=np.zeros((size,78,11),np.float32);targets=np.zeros_like(states)
    navs=np.ones((size,79));extra=np.zeros((size,78),np.float32)
    for t,path in enumerate(paths):
        prev=past[-1] if t==0 else close[t-1];visible=prev if t==0 else delay[t-1]
        states[:,t]=drift(w,visible/prev)[0]
        ef,until=drift(w,price[t]/prev);base,_=value(ef,ef,path)
        solver=Solver(path)
        unique,inv=np.unique(ef,axis=0,return_inverse=True)
        proposals=np.stack([solver.solve(v) for v in unique])
        codes,dec=original([dict(weights=v,pool_size=10) for v in proposals])
        cand=np.stack(dec)[inv];u,fee=value(ef,cand,path)
        old=np.broadcast_to(legacy_w[t],cand.shape);ou,of=value(ef,old,path)
        switch=(ou>u+1e-12) | ((abs(ou-u)<=1e-12)&(of>fee))
        cand[switch]=old[switch];u=np.where(switch,ou,u);fee=np.where(switch,of,fee)
        trade=u>base+.0001
        # Compare against the archived teacher on exactly this account state.
        archived,_=value(ef,np.broadcast_to(old_decoded[t],cand.shape),path)
        extra[:,t]=np.where(trade,u,base)-np.where(archived>base+.0001,archived,base)
        actions[:,t]=trade;targets[:,t]=np.where(trade[:,None],cand,ef)
        for i in np.flatnonzero(trade):
            token=legacy[t] if switch[i] else codes[inv[i]]
            tokens[i,t,:len(token)]=token
        w,after=drift(np.where(trade[:,None],cand,ef),close[t]/price[t])
        navs[:,t+1]=navs[:,t]*until*np.where(trade,fee,1.)*after
    assert np.isfinite(navs).all() and np.allclose(states.sum(2),1,atol=1e-6)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,action=actions,tokens=tokens,state_weights=states,targets=targets,nav=navs,gain=extra)
    os.replace(tmp,dest);return g


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('split');ap.add_argument('--jobs',type=int,default=12);ap.add_argument('--one',action='store_true');args=ap.parse_args()
    init(args.split)
    if args.one:print(group(0),flush=True)
    else:
        with ProcessPoolExecutor(args.jobs,mp_context=get_context('fork')) as ex:
            for i,_ in enumerate(ex.map(group,range(len(source['day'])))):
                if i%50==0:print(args.split,i+1,'/',len(source['day']),flush=True)
