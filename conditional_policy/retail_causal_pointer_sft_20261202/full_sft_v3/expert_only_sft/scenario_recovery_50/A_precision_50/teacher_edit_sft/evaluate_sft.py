"""Calibrate on held-out validation dates, then compare locked SFT policies on identical expert prefixes."""
import sys
import json
import csv
import itertools
import numpy as np
import torch
from sft_cache import HERE,data,load_pt,write
from structure_sft import Structure,splits
from action_sft import Action,design
from native_shape_sft import Shape,unpack
from full_policy import decoded
from all_evaluation import breakdown
from test_precision import events
from precision_policy import OLD_T

STRUCTURES=('direct','edit','edit_wide')
def restore(m,name):
    m.load_state_dict(load_pt(HERE/(name+'.pt')));return m.cuda().eval()

@torch.inference_mode()
def proposals(split):
    torch.set_num_threads(1);d=data(split)
    features=design(d);gate=restore(Action(features.shape[1]),'gate')
    ids=torch.where(~splits(d))[0] if split=='validation' else torch.arange(len(features),device='cuda')
    base=load_pt(HERE/(split+'_proposals.pt')).cuda();sh=restore(Shape(),'shape')
    structs={s:restore(Structure(s),s) for s in STRUCTURES}
    parts={}
    def add(k,t):parts.setdefault(k,[]).append(t.cpu().numpy())
    for ix in ids.split(1500):
        x=d['x'][ix];g=d['g'][ix];h=d['prev'][ix];bk=base[ix]
        add('gold',d['gold'][ix]);add('cur',d['cur'][ix]);add('day',d['day'][ix]);add('old',bk)
        add('old_go',d['score'][ix]>=OLD_T);add('p',gate(features[ix],d['score'][ix]).sigmoid())
        o,_=unpack(bk)
        bs=((o[:,:,None]==torch.arange(1,12,device=x.device)[None,None,:])).any(1)
        add('old_shape',sh.distribution(x,g,bs,h))
        ref=d['gold'][ix].clone();tr=ref[:,0]>0
        if tr.any():ref[tr]=sh.distribution(x[tr],g[tr],d['w'][ix][tr]>0,h[tr])
        add('oracle',ref)
        for name,m in structs.items():
            sup=m.predict(x,g);_,cnt,j=m(x,g)
            prob=(cnt if name=='direct' else j.flatten(1)).softmax(1).amax(1)
            add(name,sh.distribution(x,g,sup,h));add(name+'_confidence',prob)
    a={k:np.concatenate(v) for k,v in parts.items()}
    np.savez_compressed(HERE/(split+'_sft_predictions.npz'),**a)
    return a

def gate_choice(a):
    y=a['gold'][:,0]>0
    def stats(go):
        acc=np.mean(go==y);rec=go[y].mean();bal=(rec+(~go[~y]).mean())/2
        return dict(acc=float(acc),rec=float(rec),score=float((acc+bal)/2))
    choices=[dict(threshold=None,**stats(a['old_go']))]+[dict(threshold=t/100,**stats(a['p']>=t/100)) for t in range(20,66)]
    old=choices[0];valid=[i for i in choices if i['acc']>=old['acc']-.003 and i['rec']>=old['rec']]
    return max(valid,key=lambda i:i['score']),choices

def members(c):
    order=c[:,0,None]//12**np.arange(11)%12
    return (np.left_shift(1,(order-1).clip(0))* (order>0)).sum(1)
def combine(a,params):
    which,minimum,shape=params
    bk=a['old'];cand=a[which] if which!='old' else bk
    prefer=(a[which+'_confidence']>=minimum) if which!='old' else np.zeros(len(bk),bool)
    mixed=np.where(prefer[:,None],cand,bk)
    same=members(mixed)==members(bk)
    proposed=np.where(prefer[:,None],cand,a['old_shape'])
    if shape=='legacy_if_same':return np.where(same[:,None],bk,proposed)
    if shape=='learned':return proposed
    n=((bk[:,0,None]//12**np.arange(11)%12)>0).sum(1)
    return np.where((same&(n<=2))[:,None],bk,proposed)

def flags(gold,key,go):
    y=decoded(gold);w=decoded(key);k=(y>0).sum(1)
    return k,{'support':((w>0)==(y>0)).all(1)&go,'exact':(gold==key).all(1)&go,
              'near':((w>0)==(y>0)).all(1)&(np.abs(y-w).max(1)<=.05+1e-8)&go}
def calmetrics(k,flags):
    den=np.bincount(k,minlength=12)[1:];out={}
    for name,hit in flags.items():
        nums=np.bincount(k,weights=hit,minlength=12)[1:]
        out[name]=float(nums.sum()/den.sum());out['macro_'+name]=float((nums[den>0]/den[den>0]).mean())
    out['score']=.4*out['exact']+.15*out['macro_exact']+.2*out['support']+.15*out['macro_support']+.1*out['macro_near']
    return out
def lock():
    a=proposals('validation')
    gate,gates=gate_choice(a);go=a['old_go'] if gate['threshold'] is None else a['p']>=gate['threshold']
    # Cache decoded flag arrays so calibration does not repeatedly decode full portfolios.
    k,f=flags(a['gold'],a['old'],go)
    base=calmetrics(k,f)
    options=[]
    for src in ('old',*STRUCTURES):
        for prob,sh in itertools.product(([0] if src=='old' else [0,.4,.60,.8]),['legacy_if_same','legacy_small','learned']):
            cfg=[src,prob,sh];fp=flags(a['gold'],combine(a,cfg),go)[1]
            options.append(dict(config=cfg,**calmetrics(k,fp)))
    allowed=[v for v in options if v['macro_support']>=base['macro_support']-.01 and v['exact']>=base['exact']-1e-9]
    chosen=max(allowed,key=lambda v:v['score'])
    write('selection.json',dict(gate=gate,structure=chosen,validation_dates=len(np.unique(a['day'])),baseline_fields_at_selected_gate=base,
        gate_candidates=gates,structure_candidates=options))
    print('locked',gate,chosen,flush=True)

def paired(k,ga,gb,day):
    u,idx=np.unique(day,return_inverse=True);m=len(u)
    rng=np.random.default_rng(1312);pick=((rng.integers(m,size=(2500,(m+4)//5,1))+np.arange(5))%m).reshape(2500,-1)[:,:m]
    out={}
    for name in ga:
        a,ad=ga[name];b,bd=gb[name]
        def boot(num,den):
            n=np.bincount(idx,weights=num,minlength=m);d=np.bincount(idx,weights=den,minlength=m)
            return n[pick].sum(1)/d[pick].sum(1).clip(1)
        out[name]=np.quantile(boot(b,bd)-boot(a,ad),[.025,.975]).tolist()
    return out

def summary(a,key):
    gold=a['gold'];cur=a['cur']
    table,conf=breakdown(gold,key,cur);vals=events(gold,key,cur)
    stats={k:float(n.sum()/max(1,d.sum())) for k,(n,d) in vals.items()}
    active=[r for r in table[1:] if r['labels']>0]
    for field in ('support','exact','near_5pp','correct_count'):
        stats['macro_'+field]=float(np.mean([r[field]/r['labels'] for r in active]))
    go=key[:,0]>0
    k,fl=flags(gold,key,go)
    add={'support':(fl['support']&(k>0),k>0),'near':(fl['near']&(k>0),k>0)}
    vals.update(add)
    for name,(num,den) in add.items():stats[name]=float(num.sum()/den.sum())
    return dict(stats=stats,table=table,confusion=conf),vals

def test():
    lock=json.loads((HERE/'selection.json').read_text())
    a=proposals('test');cfg=lock['structure']['config'];t=lock['gate']['threshold']
    go=a['old_go'] if t is None else a['p']>=t
    decoded_policy=combine(a,cfg)
    keys={'baseline':a['old']*a['old_go'][:,None],
          'gate_only':a['old']*go[:,None],
          'shape_only':a['old_shape']*a['old_go'][:,None],
          **{s:a[s]*a['old_go'][:,None] for s in STRUCTURES},
          'fields_only':decoded_policy*a['old_go'][:,None],
          'final':decoded_policy*go[:,None]}
    out={};groups={}
    for n,key in keys.items():out[n],groups[n]=summary(a,key)
    with np.load(HERE.parent/'all_counts/allocation/test_decisions.npz') as ref:
        np.testing.assert_array_equal(keys['baseline'],ref['key'].reshape(-1,3))
    base=out['baseline']['stats']
    old=json.loads((HERE.parent/'all_counts/allocation/test.json').read_text())['stats']
    assert max(abs(base[n]-v) for n,v in old.items())<1e-6
    ci=paired(None,groups['baseline'],groups['final'],a['day'])
    np.savez_compressed(HERE/'test_final.npz',pred=keys['final'],baseline=keys['baseline'],gold=a['gold'],day=a['day'])
    write('test_results.json',dict(arms=out,delta_ci95=ci,config=cfg,threshold=t))
    print('baseline',base,'final',out['final']['stats'],flush=True)
if __name__=='__main__':{'lock':lock,'test':test}[sys.argv[1]]()

