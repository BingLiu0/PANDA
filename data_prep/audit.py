"""Independently replay every generated user and expert using dollar positions and cash."""
from collections import Counter
import csv,gzip,json
from pathlib import Path
import numpy as np
from generate import CODEC,ROOT,SECTORS,schedule
from dataset import reward,quota,load_stage,sft_sample
from environment import PortfolioEnv

def pct(x):return float(np.mean(x)*100)
def hist(x):return {str(k):int(v) for k,v in sorted(Counter(x).items())}
def stats(x):return [float(i) for i in np.percentile(x,[10,50,90])]
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
panel=dict(np.load(ROOT/'market/panel.npz'));dates=panel['dates'];symbols=panel['symbols']
labels=schedule(dates);summ={};all_ids=set()
universe={x['symbol']:x['index'] for x in json.loads((Path(__file__).with_name('universe.json')).read_text())['ordered_assets']}
assert set(symbols)<=universe.keys()
with (ROOT/'market/symbols.csv').open('w') as file:
    table=csv.writer(file);table.writerow(['panel_index','symbol','global_tokenizer_index','sector'])
    for i,s in enumerate(symbols):table.writerow([i,s,universe[s],next(k for k,v in SECTORS.items() if s in v)])
for stage in ['sft','rl']:
 for split in ['train','validation','test']:
    ps,a=load_stage(stage,split);n=len(ps);p=ROOT/'output'/stage/split
    ids=set(q['id'] for q in ps);assert len(ids)==n and not ids & all_ids;all_ids|=ids
    met=a['metrics'];initial=a['initial'];gidx=a['group']
    qs=(initial[:,:-1]>0).sum(1)
    assert not np.any(initial<0) and np.allclose(initial.sum(1),1) and initial[:,:-1].max()<=.5
    assert sum(qs==0)==n//10 and sum(qs<=3)==3*n//5
    sector_counts=Counter()
    for q,w in zip(ps,initial):
        sector_counts.update({s for s,names in SECTORS.items() if any(j in names and v>0 for j,v in zip(q['pool'],w[:-1]))})
    assert sector_counts['金融']==round(.58*n) and sector_counts['信息技术']==round(.51*n)
    E=a['reference_legs'];events={}
    for i,t,c,v in E:events.setdefault((gidx[int(i)],int(t)),[]).append((int(i),int(c),v))
    nsteps=int((78*a['horizon'][gidx]).sum())
    summary=dict(accounts=n,steps=nsteps,days=int(len(np.unique(a['day']))),pool_days=len(a['day']),
        first=str(dates[a['day'].min()]),last_decision=str(dates[(a['day']+a['horizon']-1).max()]),
        last_market=str(dates[(a['day']+a['horizon']-1+(stage=='sft')).max()]),
        holdings=hist(qs),frequency_bins=hist(q['annual_frequency_bin'] for q in ps),
        risk_tiers=hist(q['risk_tier'] for q in ps),styles=hist(q['strategy'] for q in ps),
        sector_account_pct={k:100*v/n for k,v in sector_counts.items()},horizons=hist(a['horizon'][gidx]),
        user_net_pct=pct(met[:,1]),hold_net_pct=pct(met[:,0]),user_mdd_pct=pct(met[:,2]),
        reference_legs=len(E),no_budget_pct=pct(met[:,4]==0),
        drawdown_exceed_pct=pct(met[:,2]>[q['max_drawdown'] for q in ps]),
        user_return_pct_p10_p50_p90=stats(100*met[:,1]))
    if stage=='sft':
        codes=json.loads((p/'portfolio_codebook.json').read_text());lookup=np.array([CODEC.decode(z,10) for z in codes])
        refs=a['portfolio_code'];sel=refs>=0;assert np.array_equal(sel,a['action'].astype(bool))
        assert np.isfinite(lookup).all() and (lookup>=0).all()
        assert np.allclose(lookup.sum(1),1.,rtol=0.,atol=1e-10)
        stock_max=lookup[refs[sel],:-1].max(axis=1)
        summary['trade_over_50pct_stock_pct']=pct(stock_max>.5)
        summary['trade_all_in_one_stock_pct']=pct(np.isclose(stock_max,1.,rtol=0.,atol=1e-12))
        ns=(lookup[refs[sel],:-1]>0).sum(1);mask=a['loss_mask']
        w=a['windows']; assert w[:,2].sum()==nsteps and np.all((w[:,1]>=0)&(w[:,1]+w[:,2]<=78))
        for k in range(1,len(w)):
            assert w[k,1]==(w[k-1,1]+w[k-1,2] if w[k,0]==w[k-1,0] else 0)
        sample=sft_sample(panel,a,0,65,10);assert sample['market_5m'].shape==(10,10,32,6) and sample['history_portfolio'].shape==(64,12)
        packed=a['complete_codes']
        packed_lib=np.full((len(codes),12),-1,np.int32)
        for i,token in enumerate(codes):packed_lib[i,:len(token)]=token
        assert np.array_equal(packed[sel],packed_lib[refs[sel]])
        hold_codes=packed[~sel];unique,inverse=np.unique(hold_codes,axis=0,return_inverse=True)
        decoded=np.stack([CODEC.decode(row[row>=0].tolist(),10) for row in unique])
        truth=a['state_weights'][~sel];assert np.array_equal(decoded[inverse]>0,truth>0)
        summary['hold_code_p95_l1']=float(np.percentile(abs(decoded[inverse]-truth).sum(1),95))
        summary['two_stocks_at_least_5pct_pct']=pct((lookup[refs[sel],:-1]>=.05).sum(1)>=2)
        summary['cold_start_trade_pct']=pct(sel[:,0]);summary['later_trade_pct']=pct(sel[:,1:])
        kept_cash=ns==0
        summary.update(trades=int(sel.sum()),hold_pct=pct(~sel),loss_points=int(mask.sum()),loss_trade_pct=pct(sel[mask]),
            trade_stock_counts=hist(ns),multi_trade_pct=pct(ns>=2),cash_trade_pct=pct(kept_cash),
            expert_return_pct=pct(met[:,6]),expert_excess_pp=pct(met[:,7]),expert_beats_hold_pct=pct(met[:,7]>1e-8),
            expert_return_pct_p10_p50_p90=stats(100*met[:,6]),negative_expert_pct=pct(met[:,6]<0),windows=len(w),
            lengths=hist(w[:,2]),distinct_traded_codes=len(np.unique(refs[sel])))
    fills_file=gzip.open(p/'reference_fills.csv.gz','wt',encoding='utf-8',newline='')
    fw=csv.writer(fills_file);fw.writerow(['account','decision_unix_s','fill_unix_s','symbol','signed_shares','price_usd','fee_usd','cash_after_usd'])
    discrepancy=0.
    # Full replay independent of the normalized-weight state recurrence used to build.
    for g,(d,pool,h) in enumerate(zip(a['day'],a['pool'],a['horizon'])):
        ix=np.flatnonzero(gidx==g);loc={j:k for k,j in enumerate(ix)}
        split_label='test' if split=='test' else stage+'_'+split
        assert np.all(labels[d:d+h+(stage=='sft')]==split_label)
        old=panel['bars'][d-1,-1,pool,3].astype(float);stocks=initial[ix,:10]/old;cash=initial[ix,-1].copy()
        peak=np.ones(len(ix));dd=np.zeros(len(ix));stock2=stocks.copy();cash2=cash.copy()
        nslegs=np.zeros(len(ix))
        for t in range(78*h):
            day=d+t//78;j=t%78
            fill=panel['fill'][day,j,pool].astype(float);close=panel['bars'][day,j,pool,3].astype(float)
            assert np.isfinite(fill).all() and np.isfinite(close).all()
            nav=stocks@fill+cash;peak=np.maximum(peak,nav);dd=np.maximum(dd,1-nav/peak)
            for row,c,v in events.get((g,t),[]):
                k=loc[row];notional=v*nav[k];stocks[k,c]+=notional/fill[c];cash[k]-=notional+.0005*abs(notional);nslegs[k]+=1
                capital=ps[row]['initial_nav'];time=int(panel['opening'][day]+j*300)
                fw.writerow([ps[row]['id'],time,time+60,symbols[pool[c]],notional*capital/fill[c],fill[c],.0005*abs(notional)*capital,cash[k]*capital])
            nav=stocks@close+cash;peak=np.maximum(peak,nav);dd=np.maximum(dd,1-nav/peak)
            assert min(cash.min(),stocks.min())>=-1e-9
            if stage=='sft':
                mask=sel[ix,t];target=lookup[refs[ix[mask],t]]
                old_notionals=stock2[mask]*fill;prev=old_notionals.sum(1)+cash2[mask]
                val=prev.copy()
                for _ in range(5):
                    val=prev-.0005*abs(val[:,None]*target[:,:-1]-old_notionals).sum(1)
                stock2[mask]=val[:,None]*target[:,:-1]/fill;cash2[mask]=val*target[:,-1]
                discrepancy=max(discrepancy,float(abs(stock2@close+cash2-a['nav'][ix,t+1]).max()))
        discrepancy=max(discrepancy,float(abs(nav-1-met[ix,1]).max()),float(abs(dd-met[ix,2]).max()))
        assert np.array_equal(nslegs,met[ix,3]) and np.all(nslegs<=met[ix,4])
        hold=(initial[ix,:10]/old)@close+initial[ix,-1];assert np.allclose(hold-1,met[ix,0],atol=1e-9)
    fills_file.close()
    assert discrepancy<2e-6
    summary['max_replay_error_per_initial_nav']=discrepancy
    if stage=='rl':
        for h in [1,2,5]:
            i=int(np.flatnonzero(a['horizon'][gidx]==h)[0]);env=PortfolioEnv(panel,ps,a,i,CODEC)
            for k in range(h*78):
                obs,rew,done,info=env.step()
            assert done and abs(info['net_return']-met[i,0])<1e-9 and info['legs']==0
            assert np.isclose(rew,-max(0,info['mdd']-ps[i]['max_drawdown']))
        assert reward(.1,0,.12,.1,3,1)<reward(.1,0,.1,.1,1,1)
    summ[stage+'_'+split]=summary;print(stage,split,discrepancy,flush=True)
assert len(all_ids)==28000
dump(ROOT/'output/audit.json',summ)
