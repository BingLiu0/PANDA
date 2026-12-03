import json
import sys
import numpy as np
from paths import DATA,HERE,ROOT
from generate import CODEC,fixed_paths


def token_key(token):
    order,shape=CODEC.parse(list(map(int,token)),10)
    return [sum((int(c)+1)*12**j for j,c in enumerate(order)),
            sum(int(c)*256**j for j,c in enumerate(shape[:4])),
            sum(int(c)*256**j for j,c in enumerate(shape[4:]) )]


def market_day(p,day,pool):
    hist=p['bars'][day-1:day+1][:,:,pool,:].reshape(156,10,6).astype(np.float64)
    windows=hist[(78+np.maximum(-1,np.arange(78)-2))[:,None]+np.arange(-31,1)]
    px=windows[:,:,:,3]
    visible=np.vstack([px[0,-1],p['delayed'][day,:77][:,pool]])
    ret=np.diff(np.log(px),axis=1)
    lr=np.log(visible[:,None,:]/px[:,[-1,-2,-4,-8,-16,-32]])*100
    return np.stack([*np.moveaxis(lr,1,0),ret.std(1)*100,ret[:,-8:].std(1)*100,
        np.log(px[:,-1]/px.max(1))*100,np.log(px[:,-1]/px.min(1))*100,
        np.log(windows[:,-1,:,4]/windows[:,:,:,4].mean(1))],-1)


def remap(keys,rank):
    digits=(keys[...,0,None]//(12**np.arange(11)))%12
    order=np.take_along_axis(np.broadcast_to(rank[...,None,:],(*digits.shape[:-1],11)),
                             np.maximum(0,digits-1),axis=-1)+1
    out=keys.copy();out[...,0]=np.where(digits>0,order,0)@(12**np.arange(11))
    return out


def features(w,market,t,history,last):
    p=np.lexsort((-market[:,:,3],-w[:,:10]),axis=1)
    a=np.take_along_axis(np.concatenate([w[:,:10,None],market],-1),p[:,:,None],axis=1)
    rank=np.argsort(np.column_stack([p,np.full(len(w),10)]),axis=1)
    lag=np.minimum(t-last,65);valid=lag<=64
    aux=np.column_stack([np.full(len(w),(t%78)/78),w[:,10],np.sqrt(lag/65),a[:,:3,0]])
    return np.column_stack([a.reshape(len(w),-1),aux]).astype('f4'),remap(history*valid[:,:,None],rank),rank


def assemble(split):
    src=dict(np.load(DATA/'output/sft'/split/'trajectories.npz'));panel=dict(np.load(DATA/'market/panel.npz'))
    n=len(src['group']);G=len(src['day']);A=np.zeros((n,78),bool);T=np.full((n,78,12),-1,'i4')
    W=np.zeros((n,78,11),'f4');nav=np.zeros((n,79));gain=np.zeros((n,78),'f4')
    for g in range(G):
        z=np.load(HERE/'data'/split/f'{g:04}.npz');ids=z['ids']
        assert np.array_equal(ids,np.flatnonzero(src['group']==g))
        A[ids]=z['action'];T[ids]=z['tokens'];W[ids]=z['state_weights'];nav[ids]=z['nav'];gain[ids]=z['gain']
    lib,inv=np.unique(T[A],axis=0,return_inverse=True);tokens=[row[row>=0].tolist() for row in lib]
    loc=HERE/'data'/split
    ids=np.full(A.shape,-1,'i4');ids[A]=inv
    # Materialize the new teacher trajectory and the original canonical TRADE tokens for reuse.
    np.savez_compressed(loc/'trajectories.npz',group=src['group'],day=src['day'],pool=src['pool'],initial=src['initial'],
                        action=A,state_weights=W,portfolio_code=ids,nav=nav,windows=src['windows'],teacher_gain=gain)
    (loc/'portfolio_codebook.json').write_text(json.dumps(tokens))
    lookup=np.vstack([np.array([token_key(t) for t in tokens]),np.zeros((1,3),'i8')])
    gold=lookup[ids];x=np.empty((n,78,133),'f4');M=np.empty((n,78,8,3),'i8');Y=np.empty((n,78,3),'i8')
    P=np.empty((n,78,11),'u1');paths=[];old_perm=np.empty_like(P)
    for g,(day,pool) in enumerate(zip(src['day'],src['pool'])):
        users=np.flatnonzero(src['group']==g);market=market_day(panel,day,pool)
        bars=panel['bars'][day:day+2,:,:,3][:,:,pool].reshape(156,10).astype(float)
        paths.append(fixed_paths(bars,panel['fill'][day][:,pool].astype(float),panel['at_open'][day+1][:,pool].astype(float)))
        hist=np.zeros((len(users),8,3),'i8');last=np.full((len(users),8),-10000)
        for t in range(78):
            m=np.broadcast_to(market[t],(len(users),10,11));w=W[users,t]
            xx,mem,rank=features(w,m,t,hist,last);x[users,t]=xx;M[users,t]=mem
            Y[users,t]=remap(gold[users,t,None,:],rank)[:,0];P[users,t]=np.argsort(rank,axis=1)
            op=np.lexsort((-m[:,:,3],-src['state_weights'][users,t,:10]),axis=1)
            old_perm[users,t]=np.column_stack([op,np.full(len(users),10)])
            go=A[users,t];hist[go,1:]=hist[go,:-1];hist[go,0]=gold[users[go],t]
            last[go,1:]=last[go,:-1];last[go,0]=t
    np.savez(loc/'joint.npz',x=x,m=M,y=Y,action=A,day=src['day'],group=src['group'],perm=P)
    np.savez_compressed(loc/'shared.npz',path=np.asarray(paths,'f4'),old_perm=old_perm)
    count=lib[inv,0]
    report=dict(accounts=n,groups=G,decisions=A.size,trades=int(A.sum()),trade_count_groups=[int((np.minimum(count,3)==k).sum()) for k in (1,2,3)],
      old_trades=int(src['action'].sum()),mean_same_state_gain_bp=float(gain.mean()*1e4),negative_over_01bp=int((gain<-.00001).sum()),
      expert_mean_daily_return=float((nav[:,-1]-1).mean()),original_expert_mean_daily_return=float((src['nav'][:,-1]-1).mean()))
    (loc/'summary.json').write_text(json.dumps(report,indent=2));print(split,report,flush=True)

if __name__=='__main__':assemble(sys.argv[1])
