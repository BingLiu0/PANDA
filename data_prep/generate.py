import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from dataset import ROOT, post_fee, reward, quota
CODEDIR=Path(__file__).resolve().parents[1]/"tokenizer"
sys.path.insert(0,str(CODEDIR))
from joint_codec import JointCodec
CODEC=JointCodec.load(CODEDIR/'frozen')
RNG_SEED=20261130
SECTORS=json.loads(Path(__file__).with_name('sectors.json').read_text())
SECTORS['金融'].append('NLY')
SECTORS.pop('房地产')
STYLES=['defensive','multifactor','momentum','reversal']
def jsonout(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))

def assigned(rng,n,percents):
    a=np.repeat(np.arange(len(percents)),np.asarray(percents)*n//100)
    rng.shuffle(a)
    return a

def sector_flags(rng,counts):
    # The pools contain 2 financial, 3 technology and 5 other names.
    def take(required,possible,frac):
        flags=required.copy()
        avail=np.flatnonzero(~flags & possible)
        sel=rng.choice(avail,round(len(counts)*frac)-int(flags.sum()),replace=False)
        flags[sel]=True
        return flags
    fin=take(counts>8,counts>0,.58)
    tech=take(counts>5+2*fin,(counts>fin.astype(int)),.51)
    return fin,tech

def schedule(dates):
    # Reserve a contiguous 7-session slice in each development month.
    labels=np.full(len(dates),'buffer',dtype='U16')
    for month in np.unique(np.char.substr(dates,0,7) if hasattr(np.char,'substr') else [s[:7] for s in dates]):
        ix=np.flatnonzero([d.startswith(month) for d in dates])
        if '2024-06'<=month<='2025-05' or '2025-06'<=month<='2025-12':
            stage='sft' if month<='2025-05' else 'rl'
            labels[ix]=stage+'_train'
            labels[ix[6:13]]=stage+'_validation'
        elif '2026-01'<=month<='2026-10': labels[ix]='test'
    return labels

def score(past,style):
    r=np.diff(np.log(past),axis=0)
    vol=r.std(0)+.0001
    trend=(np.log(past[-1]/past[0])/vol).clip(-12,12)
    short=(np.log(past[-1]/past[-5])/vol).clip(-6,6)
    z=(np.log(vol)-np.log(vol).mean())/(np.log(vol).std()+.05)
    return [-z+.12*trend,.35*trend-.45*z-.12*short,.65*trend+.22*short,-.65*short-.18*z][style]

def projected_shapes(path, past):
    """Conditional-gradient optimizer on the long-only simplex, all time points batched."""
    T=len(path); idx=np.arange(T); D=path.shape[2]
    wealth=np.zeros((T,D)); wealth[:,-1]=1
    def vertex(g):
        w=np.zeros_like(g)
        w[idx,g.argmax(axis=1)]=1.0
        return w
    # several feasible starts include a causal risk-scaled momentum portfolio
    starts=[wealth.copy(),vertex(path[:,-1]-1)]
    alloc=np.zeros_like(wealth)
    for t in range(T):
        lag=int(t>0); raw=score(past[t-lag:t+32-lag],1)
        names=np.argsort(-raw)[:4];alloc[t,names]=[.33,.26,.22,.12];alloc[t,-1]=.07
    starts.append(alloc)
    best=np.full(T,-np.inf);chosen=wealth.copy()
    for w in starts:
        for it in range(13):
            line=np.einsum('tpk,tk->tp',path,w)
            peak=np.maximum.accumulate(line,axis=1)
            trough=(peak-line).argmax(1)
            peak_idx=np.where(np.arange(line.shape[1])<=trough[:,None],line,-np.inf).argmax(1)
            util=line[:,-1]-1-(peak[idx,trough]-line[idx,trough])
            better=util>best
            chosen[better]=w[better];best[better]=util[better]
            gradient=path[:,-1]-(path[idx,peak_idx]-path[idx,trough])
            w=w+(2/(it+3))*(vertex(gradient)-w)
    chosen[chosen<.0005]=0
    # preserve absolute stock weights, move sub-threshold mass to cash.
    chosen[:,-1]+=1-chosen.sum(1)
    chosen=np.maximum(chosen,0);chosen/=chosen.sum(1,keepdims=True)
    toks,ws=CODEC.roundtrip_many([dict(weights=w,pool_size=10) for w in chosen])
    return toks,np.stack(ws)

def fixed_paths(closes,prices,opens):
    # closes[0] is first 5m close; target at next session same decision time.
    paths=np.stack([np.vstack([closes[t:78],opens[0:1],closes[78:78+t],opens[t:t+1]])/prices[t] for t in range(78)])
    paths=np.concatenate([np.ones((78,1,10)),paths],axis=1)
    return np.concatenate([paths,np.ones((*paths.shape[:2],1))],axis=2)

def profile_pack(n,rng):
    counts=assigned(rng,n,[10,10,20,20,6,6,6,6,6,5,5]);fin,tech=sector_flags(rng,counts)
    freq=assigned(rng,n,[25,31,36,8]); risk=assigned(rng,n,[10,48,32,8,2])
    annual=np.where(freq==0,0,np.where(freq==1,rng.integers(1,4,n),np.where(freq==2,
          np.rint(np.exp(rng.uniform(np.log(4),np.log(504),n))),rng.integers(1,25,n)))).astype(int)
    lower=np.array([.015,.05,.12,.22,.05])[risk];upper=np.array([.05,.12,.22,.35,.22])[risk]
    budget=rng.uniform(lower,upper);review=assigned(rng,n,[27,73])
    style=np.where(risk==0,0,np.where(risk==1,1,rng.choice([2,3],n)))
    style=np.where(risk==4,rng.integers(0,4,n),style)
    return counts,fin,tech,freq,risk,annual,budget,review,style

def make(stage,split,n,seed,panel,*,pool_seed=None,output_root=None):
    pool_rng=np.random.default_rng(pool_seed) if pool_seed is not None else None
    rng=np.random.default_rng(seed); dest=(output_root or ROOT/'output')/stage/split;dest.mkdir(exist_ok=True,parents=True)
    dates=panel['dates'];symbols=panel['symbols'];lengths=panel['lengths'];bars=panel['bars']
    close=bars[:,:,:,3];exe=panel['fill'];labels=schedule(dates)
    target='test' if split=='test' else stage+'_'+split
    sectors=np.asarray([next(s for s,names in SECTORS.items() if sym in names) for sym in symbols])
    freq_names=['none','one_to_three','four_plus','unreported']
    counts,fin,tech,freq,risk,annual,budget,review,style=profile_pack(n,rng)
    phases=rng.random(n);capitals=np.exp(rng.uniform(np.log(10000),np.log(500000),n))
    periods=np.ones(n,int) if stage=='sft' else rng.permutation(np.resize([1,2,5],n))
    groups=[];gidx=np.empty(n,int)
    for h in sorted(set(periods)):
        valid=[]
        for d in range(1,len(dates)-h-(stage=='sft')+1):
            end=d+h+(stage=='sft')
            if not np.all(labels[d:end]==target) or not np.all(lengths[d-1:end]==78): continue
            # Warm-up from previous session is observable. Exclude previous development validation prices from training.
            if split=='train' and labels[d-1].endswith('validation'):continue
            pieces=close[d-1:end].reshape(-1,len(symbols))
            good=np.isfinite(pieces).all(0)
            safe=np.where(pieces>0,pieces,1)
            good &= (np.abs(np.diff(np.log(safe),axis=0)).max(0)<np.log(1.25))
            # Fill completeness permits a replay with no fabricated execution prices.
            good &= np.isfinite(exe[d:d+h]).all((0,1))
            good &= np.isfinite(panel['delayed'][d:d+h]).all((0,1))
            if stage=='sft':good &= np.isfinite(panel['at_open'][d+1]).all(0)
            sets=[np.flatnonzero(good & x) for x in [sectors=='金融',sectors=='信息技术',~np.isin(sectors,['金融','信息技术'])]]
            if any(len(s)<k for s,k in zip(sets,[2,3,5])):continue
            valid.append((d,sets))
        if not valid:raise ValueError(('no scenarios',stage,split,h))
        ids=np.flatnonzero(periods==h);rng.shuffle(ids)
        # Several independently drawn pools per date; all account states remain individual.
        ng=min(len(ids),max(len(valid),int(np.ceil(len(ids)/18))))
        dates_order=rng.permutation(np.resize(np.arange(len(valid)),ng))
        for i,account_ids in enumerate(np.array_split(ids,ng)):
            d,sets=valid[dates_order[i]]
            pool=rng.permutation(np.concatenate([rng.choice(s,k,replace=False) for s,k in zip(sets,[2,3,5])]))
            if pool_rng is not None:
                pool=pool_rng.permutation(np.concatenate([
                    pool_rng.choice(s,k,replace=False) for s,k in zip(sets,[2,3,5])
                ]))
            gidx[account_ids]=len(groups);groups.append((d,pool,int(h),account_ids))
    states=np.zeros((n,78,11),'f4') if stage=='sft' else None
    action=np.zeros((n,78),np.int8) if stage=='sft' else None
    observed_nav=np.zeros((n,78),np.float32) if stage=="sft" else None
    nav=np.zeros((n,79),'f4') if stage=='sft' else None
    # Trade code references are shared across accounts. HOLD's code represents a separate copy action.
    codeids=np.full((n,78),-1,np.int32) if stage=='sft' else None
    codes=[];codeindex={}
    def intern(t):
        t=tuple(int(y) for y in t)
        if t not in codeindex:codeindex[t]=len(codes);codes.append(t)
        return codeindex[t]
    initial=np.zeros((n,11));records=[None]*n;results=np.zeros((n,8))
    ledger_events=[]
    for gi,(day,pool,h,ids) in enumerate(groups):
        before=close[day-1,-32:][:,pool].astype(float)
        marks=close[day:day+h+(stage=='sft')][:,:,pool].reshape(-1,10).astype(float)
        price=exe[day:day+h][:,:,pool].reshape(-1,10).astype(float)
        history=np.vstack([before,marks])
        for a in ids:
            financial=sectors[pool]=='金融';technology=sectors[pool]=='信息技术'
            allowed=(~financial|fin[a])&(~technology|tech[a])
            ranks=score(before,style[a])+rng.gumbel(0,1.3,10);pos=[]
            for flag,subset in [(fin[a],np.flatnonzero(financial)),(tech[a],np.flatnonzero(technology))]:
                if flag:pos.append(subset[ranks[subset].argmax()])
            cand=[j for j in np.argsort(-ranks) if allowed[j] and j not in pos]
            pos+=cand[:counts[a]-len(pos)]
            w=np.zeros(11)
            if pos:
                exposure=rng.uniform(.45,.98)*(1 if risk[a]>0 else .7)
                v=(.4+rng.random(len(pos)))/np.std(np.diff(np.log(before[:,pos]),axis=0),axis=0).clip(.0005,None)**.35
                w[pos]=np.minimum(.495,exposure*v/v.sum())
            w[-1]=1-w.sum();initial[a]=w
            records[a]=dict(id=f'{stage}-{split}-{a:05}',start=str(dates[day]),end=str(dates[day+h-1]),sessions=h,
                            pool=symbols[pool].tolist(),initial_nav=float(capitals[a]),initial_weights=w.tolist(),
                            strategy=STYLES[style[a]],risk_tier=int(risk[a]),review_active=bool(review[a]),
                            annual_frequency_bin=freq_names[freq[a]],annual_leg_budget=int(annual[a]),
                            max_drawdown=float(budget[a]),frequency_phase=float(phases[a]))
        user=initial[ids].copy(); unav=np.ones(len(ids)); upe=unav.copy(); umdd=np.zeros(len(ids));legs=np.zeros(len(ids),int)
        ew=user.copy();enav=unav.copy();hold=user.copy();hn=unav.copy()
        if stage=='sft':
            paths=fixed_paths(marks,price,panel['at_open'][day+1][:,pool])
            tokens,candidates=projected_shapes(paths,history)
            cids=[intern(t) for t in tokens]
            nav[ids,0]=1
        for t in range(78*h):
            prev=history[31+t];settle=marks[t]; fill=price[t]
            tofill=np.r_[fill/prev,1];toclose=np.r_[settle/fill,1]
            def drift(w,r):
                v=w*r;gross=v.sum(1);return v/gross[:,None],gross
            hold,f=drift(hold,tofill*toclose);hn*=f
            # causal user comparator: order side & target share of NAV decided using completed bars.
            day_slot=t%78
            visible_mark=prev if day_slot==0 else panel['delayed'][day+t//78,day_slot-1,pool]
            user_visible,_=drift(user,np.r_[visible_mark/prev,1])
            uf,f=drift(user,tofill);unav*=f
            upe=np.maximum(upe,unav);umdd=np.maximum(umdd,1-unav/upe)
            available=quota(annual[ids],(t+1)/78,phases[ids])-legs
            for sty in np.unique(style[ids][available>0]):
                row=np.flatnonzero((style[ids]==sty)&(available>0)); shift=0 if t%78==0 else 1; alpha=score(history[t-shift:t+32-shift],sty)
                j=int(alpha.argmax()); weak=int(alpha.argmin())
                buy=(alpha[j]>.15)&(user_visible[row,-1]>.015)&(user_visible[row,j]<.46)
                sell=(~buy)&(user_visible[row,weak]>.012)&(alpha[weak]<-.15)
                size=(.035+.06*review[ids[row]])*(1+budget[ids[row]])
                amount=np.where(buy,np.minimum.reduce([size,user_visible[row,-1],.49-user_visible[row,j]]),0)
                sold=np.where(sell,np.minimum(size,user_visible[row,weak]),0)
                # Single-stock order only; other shares stay unchanged.
                chosen=row[buy|sell]
                if len(chosen):
                    signed=(amount-sold)[buy|sell];cols=np.where(buy[buy|sell],j,weak)
                    signed=np.where(signed>0,np.minimum.reduce([signed,uf[chosen,-1]/1.0005,np.maximum(0,.499-uf[chosen,cols])]),np.maximum(signed,-uf[chosen,cols]))
                    ok=np.abs(signed)>1e-8;chosen=chosen[ok];signed=signed[ok];cols=cols[ok]
                    fee=.0005*abs(signed);uf[chosen,cols]+=signed;uf[chosen,-1]-=signed+fee
                    uf[chosen]/=(1-fee[:,None]);unav[chosen]*=(1-fee);legs[chosen]+=1
                    ledger_events.extend((int(ids[k]),t,int(c),float(v)) for k,c,v in zip(chosen,cols,signed))
            user,f=drift(uf,toclose);unav*=f
            upe=np.maximum(upe,unav);umdd=np.maximum(umdd,1-unav/upe)
            if stage=='sft':
                obsmark=prev if t==0 else panel['delayed'][day,t-1,pool]
                states[ids,t],obs_factor=drift(ew,np.r_[obsmark/prev,1])
                observed_nav[ids,t]=enav*obs_factor
                ef,f=drift(ew,tofill);enav*=f
                line=ef@paths[t].T
                base=line[:,-1]-1-(np.maximum.accumulate(line,axis=1)-line).max(1)
                cand=candidates[t];cost=post_fee(ef,cand)
                timeline=cost[:,None]*(cand@paths[t].T)
                dd=(np.maximum.accumulate(np.maximum(timeline,1),axis=1)-timeline).max(1)
                trade=timeline[:,-1]-1-dd>base+.0001
                action[ids,t]=trade;codeids[ids[trade],t]=cids[t]
                ef[trade]=cand;enav[trade]*=cost[trade]
                ew,f=drift(ef,toclose);enav*=f;nav[ids,t+1]=enav
        results[ids]=np.column_stack([hn-1,unav-1,umdd,legs,quota(annual[ids],h,phases[ids]),
              reward(unav-1,hn-1,umdd,budget[ids],legs,quota(annual[ids],h,phases[ids])),enav-1, enav-hn])
    data=dict(group=gidx,day=np.asarray([g[0] for g in groups]),pool=np.stack([g[1] for g in groups]),
              horizon=np.asarray([g[2] for g in groups]),initial=initial,metrics=results if stage=="sft" else results[:,:6],
              reference_legs=np.asarray(ledger_events,dtype=float).reshape(-1,4))
    if stage=='sft':
        mask=np.ones_like(action,bool)
        if split=='train':
            for part in [np.broadcast_to(np.arange(78)==0,action.shape),np.broadcast_to(np.arange(78)>0,action.shape)]:
                keep=int((part&(action==1)).sum());negative=np.flatnonzero(part&(action==0))
                if keep<len(negative):mask.flat[rng.choice(negative,len(negative)-keep,replace=False)]=False
        data.update(action=action,portfolio_code=codeids,state_weights=states,nav=nav,observed_nav=observed_nav,loss_mask=mask)
        jsonout(dest/'portfolio_codebook.json',codes)
        windows=[]
        for a in range(n):
            start=0
            while start<78:
                block=min(78-start,int(rng.choice([1,4,8,16,32])))
                windows.append((a,start,block));start+=block
        data['windows']=np.asarray(windows,np.int32)
    np.savez_compressed(dest/'trajectories.npz',**data)
    (dest/'accounts.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
    print(stage,split,n,len(groups),len(ledger_events),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['sft','rl']);p.add_argument('split',choices=['train','validation','test']);a=p.parse_args()
    j=['train','validation','test'].index(a.split)
    make(a.stage,a.split,10000 if j==0 else 2000,RNG_SEED+j+10*(a.stage=='rl'),dict(np.load(ROOT/'market/panel.npz')))
