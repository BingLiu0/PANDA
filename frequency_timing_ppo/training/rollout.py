"""Paired account rollouts, risk/frequency utility and clipped binary PPO update."""
import numpy as np
import torch
from torch.nn import functional as F
from locations import RELEASE
from _policy import Stream, tensor, proposal, yearpart
from ledger import TargetLedger, market_day

def init_spent(s,market,name):
    # An episode opened midyear has a simulated history of spent events.
    # Vary the opening balance on training data, including near-exhausted accounts.
    cal=yearpart(market.panel['dates'][s.days])
    rng=np.random.default_rng({'train':861,'validation':862,'test':863}[name])
    spent=rng.binomial(s.annual,cal)
    if name=='train':
        subset=rng.random(len(spent))<.2
        spent[subset]=np.maximum(0,s.annual[subset]-rng.integers(0,3,subset.sum()))
    return spent

def reward(led,spent,days,return_weight=1):
    events=led.trades-spent
    overflow=np.maximum(led.trades-led.annual,0)-np.maximum(spent-led.annual,0)
    year_left=np.maximum(1,252*(1-yearpart(led.m['dates'][led.day])))
    expected=np.maximum(0,led.annual-spent)*days/year_left
    # A soft cost of spending faster than the available annual budget; no executor veto.
    return (return_weight*(led.nav-led.hnav)-np.maximum(0,led.mdd-led.ddlim)+np.maximum(0,led.hdd-led.ddlim)
            -.001*np.maximum(events-expected,0)-.005*overflow)

def day_tape(market,split,ids,d,ext):
    unique={}
    for i in ids:
        key=(int(split.days[i])+d,tuple(split.pool[i]))
        if key in unique:continue
        if ext is None:
            unique[key]=market.day(*key)
        else:
            day,pool=key
            slots=78*day+np.maximum(-1,np.arange(78)-2)
            lookup,bank=ext
            ix=lookup[slots[:,None],list(pool)]
            assert ix.min()>=0
            unique[key]=np.concatenate([np.arcsinh(market_day(market.panel,day,np.array(pool))),bank[ix]],axis=-1).astype('f4')
    return np.stack([unique[(int(split.days[i])+d,tuple(split.pool[i]))] for i in ids])

@torch.inference_mode()
def rollout(s,ix,h,initial,market,base,heads,mode,rng,ext=None,return_weight=1):
    n=len(ix); twins=mode=='pair'; copies=2 if twins else len(heads)
    ids=np.tile(ix,copies);spent=initial[ids]
    led=TargetLedger(market,s,ids);led.trades=spent.copy()
    T=78*h;stream=Stream(base.base,len(ids))
    started=np.zeros(n,bool);starts=rng.integers(0,max(1,T//2),n);starts[rng.random(n)<.5]=0
    proposals=np.zeros(len(ids),dtype=int);approvals=np.zeros_like(proposals)
    feats=[];rows=[];old=[]
    for t in range(T):
        d,j=divmod(t,78)
        if j==0:
            tape=np.tile(day_tape(market,s,ix,d,ext),(copies,1,1,1))
            md=tensor(tape)
        w,g,_=led.observe(t)
        x,ok,key,target=proposal(base,stream,md[:,j],tape[:,j],w,g,t,led)
        if twins:
            logits=heads[0](tensor(x)).cpu().numpy()
            u=np.tile(rng.random(n),2)
            go=ok & (u<1/(1+np.exp(-logits)))
            fork=np.flatnonzero(~started & (t>=starts) & ok[:n])
            if len(fork):
                assert ok[n+fork].all()
                np.testing.assert_allclose(x[fork],x[n+fork],atol=1e-4)
                go[fork]=True;go[n+fork]=False;started[fork]=True
                feats.append(x[fork].copy());old.append(logits[fork].copy());rows.append(fork)
        else:
            go=ok.copy()
            for k,head in enumerate(heads):
                seg=slice(k*n,(k+1)*n)
                if isinstance(head,float):
                    go[seg]&=rng.random(n)<head
                elif head is not None:
                    go[seg]&=(head(tensor(x[seg])).cpu().numpy()>=0)
            proposals+=ok
            approvals+=go
        post,_,_,blocked,filled=led.apply_decision(t,go,target,np.ones_like(go))
        assert not blocked.any()
        stream.append(tensor(filled),tensor(np.where(filled[:,None],key,0)),tensor(post.astype('f4')))
    util=reward(led,spent,h,return_weight)
    if twins:
        assert np.allclose(led.nav[:n][~started],led.nav[n:][~started])
        if not rows:return None
        idx=np.concatenate(rows)
        return np.concatenate(feats),np.concatenate(old),(util[idx]-util[n+idx]).astype('f4')
    data=np.column_stack([led.nav-1,led.hnav-1,led.mdd,led.hdd,led.trades-spent,
                         np.maximum(0,led.trades-led.annual),util,led.ddlim,spent,led.annual,proposals,approvals])
    return data.reshape(copies,n,-1)

def optimize(net,opt,data,rng):
    x,old,delta=[tensor(np.concatenate(v)) for v in zip(*data)]
    prob=old.sigmoid()
    # Both fork actions are evaluated. The common HOLD path cancels market-wide drift.
    adv=delta.mul(100).clamp(-10,10)
    norm=max(0.04,float(adv.abs().mean()))
    adv=adv/norm
    ap=(1-prob)*adv;an=-prob*adv
    for _ in range(6):
        for ix in np.array_split(rng.permutation(len(x)),max(1,(len(x)+63)//64)):
            l=net(x[ix])
            r1=(F.logsigmoid(l)-F.logsigmoid(old[ix])).exp()
            r0=(F.logsigmoid(-l)-F.logsigmoid(-old[ix])).exp()
            gain=prob[ix]*torch.minimum(r1*ap[ix],r1.clamp(.8,1.2)*ap[ix])
            gain+=(1-prob[ix])*torch.minimum(r0*an[ix],r0.clamp(.8,1.2)*an[ix])
            q=l.sigmoid()
            kl=q*(F.logsigmoid(l)-F.logsigmoid(old[ix]))+(1-q)*(F.logsigmoid(-l)-F.logsigmoid(-old[ix]))
            loss=-gain.mean()+.02*kl.mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    return dict(forks=len(x),trade_won=int((delta>0).sum()),mean_delta_bp=float(delta.mean())*1e4)

def batches(s,ids,size):
    for h in sorted(set(s.h[ids].tolist())):
        x=ids[s.h[ids]==h]
        for i in range(0,len(x),size):yield int(h),x[i:i+size]

def summary(a):
    return dict(n=len(a),net=float(a[:,0].mean()),hold=float(a[:,1].mean()),mdd=float(a[:,2].mean()),
                events=int(a[:,4].sum()),excess=int(a[:,5].sum()),utility=float(a[:,6].mean()),
                opportunities=int(a[:,10].sum()),approvals=int(a[:,11].sum()),dd_excess=float(np.maximum(a[:,2]-a[:,7],0).mean()),risk_violations=int((a[:,2]>a[:,7]).sum()),active=int((a[:,4]>0).sum()))
