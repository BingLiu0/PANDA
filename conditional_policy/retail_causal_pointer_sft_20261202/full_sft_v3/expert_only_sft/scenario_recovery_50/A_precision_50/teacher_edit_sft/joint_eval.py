"""Second iteration. Freeze thresholds and routing on validation before scoring test."""
import csv
import json
import sys
import numpy as np
import torch
from joint_edit_sft import JointEdit
from history_copy_sft import CopyShape
from evaluate_sft import restore,summary,paired,combine,calmetrics,members
from native_shape_sft import Shape
from full_policy import decoded
from structure_sft import splits
from sft_cache import HERE,data,write
from precision_policy import OLD_T

def count(key):return ((key[:,0,None]//12**np.arange(11)%12)>0).sum(1)
def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))
def decide(raw,p,coef,t):
    return ((1-coef)*(raw-OLD_T)*2+coef*logit(p))>=t

@torch.inference_mode()
def predict(split):
    torch.set_num_threads(1)
    a=dict(np.load(HERE/(split+'_sft_predictions.npz')));d=data(split)
    ix=torch.where(~splits(d))[0] if split=='validation' else torch.arange(len(d['g']),device='cuda')
    joined=restore(JointEdit(),'joint');shape=restore(Shape(),'shape')
    copy=restore(CopyShape(),'copy')
    lock=json.loads((HERE/'selection.json').read_text())
    first=combine(a,lock['structure']['config'])
    ctx=[]
    for i in ix.split(1024):
        p,s,conf=joined.predict(d['x'][i],d['g'][i]);k=shape.distribution(d['x'][i],d['g'][i],s,d['prev'][i])
        ctx.append((p.cpu().numpy(),conf.cpu().numpy(),k.cpu().numpy()))
    prob,conf,key=[np.concatenate(x) for x in zip(*ctx)]
    same=members(key)==members(a['old'])
    raw_key=key.copy();key=np.where(same[:,None],a['old'],key)
    alternatives={'old':a['old'],'first_round':first,'joint':key}
    for th in (.4,.65):
        alternatives['joint_conf_'+str(th)]=np.where((conf>=th)[:,None],key,first)
    one=count(a['old'])==1
    for name in ('first_round','joint','joint_conf_0.4','joint_conf_0.65'):
        alternatives[name+'_preserve_single']=np.where(one[:,None],a['old'],alternatives[name])
    def add_copy(code):
        p=[];val=[]
        for off,i in enumerate(ix.split(2048)):
            k=torch.as_tensor(code[off*2048:off*2048+len(i)],device='cuda')
            ck,sc,n=copy.candidates(d['x'][i],d['g'][i],d['prev'][i],k)
            p.append(sc.cpu().numpy());val.append(ck.cpu().numpy())
        return np.concatenate(p),np.concatenate(val)
    a['joint_raw']=raw_key;a['joint_p']=prob;a['gate_score']=d['score'][ix].cpu().numpy()
    assert np.array_equal(a['old_go'],a['gate_score']>=OLD_T)
    return a,{name:(candidate,*add_copy(candidate)) for name,candidate in alternatives.items()}

def gate_scores(go,y):
    acc=float((go==y).mean());rec=float(go[y].mean());spec=float((~go[~y]).mean())
    return acc,rec,.50*acc+.25*(rec+spec)

def benefit(gold,key,go,y):
    w=decoded(key);trade=gold[:,0]>0
    setok=((y>0)==(w>0)).all(1)&trade&go
    return dict(support=setok,exact=(gold==key).all(1)&trade&go,
                near=setok&(np.abs(w-y).max(1)<=.05+1e-8),tv=.5*np.abs(w-y).sum(1))

def lock():
    a,proposals=predict('validation');gold=a['gold'];y=gold[:,0]>0;d=a['day']
    half=np.unique(d)[len(np.unique(d))//2];folds=[d<half,d>=half]
    old=gate_scores(a['old_go'],y)
    gates=[]
    for coef in (0,.25,.5,.75,1):
        for t in ([0.] if coef==0 else np.arange(-1.3,.51,.05).round(3)):
            go=decide(a['gate_score'],a['joint_p'],coef,t)
            acc,rec,score=gate_scores(go,y)
            worst=min(gate_scores(go[f],y[f])[2]-gate_scores(a['old_go'][f],y[f])[2] for f in folds)
            if acc>=old[0]-.002 and rec>=old[1]-.003:
                gates.append(dict(mix=coef,threshold=float(t),acc=acc,rec=rec,score=score+.25*worst))
    gate=max(gates,key=lambda x:x['score'])
    go=decide(a['gate_score'],a['joint_p'],gate['mix'],gate['threshold'])
    yy=decoded(gold);n=count(gold);options=[]
    for name,(code,prob,cp) in proposals.items():
        k=count(code);base=benefit(gold,code,go,yy);copied=benefit(gold,cp,go,yy)
        thresholds=[];applied=np.zeros(len(k),bool)
        for group in [k==2,k>=3]:
            candidates=[]
            for threshold in (1.01,.60,.35,.20,.10,.05,.02):
                take=group&(prob>=threshold)&go&y
                diff=[np.count_nonzero(copied[t]&take)-np.count_nonzero(base[t]&take) for t in ('exact','near')]
                lift=sum((copied['tv'][take]-base['tv'][take]).tolist())
                if lift<=.002*max(1,(group&go&y).sum()):
                    candidates.append((diff[0]+.15*diff[1],threshold))
            _,threshold=max(candidates);thresholds.append(threshold);applied|=group&(prob>=threshold)
        m={key:np.where(applied,copied[key],base[key]) for key in ('support','exact','near')}
        metrics=calmetrics(n,m)
        selected_score=.50*metrics['exact']+.20*metrics['macro_exact']+.15*metrics['support']+.1*metrics['macro_support']+.05*metrics['near']
        options.append(dict(name=name,copy=thresholds,quality=selected_score,**metrics))
    ref=next(x for x in options if x['name']=='old')
    feasible=[x for x in options if x['support']>=ref['support']-.002 and x['exact']>=ref['exact']-.001]
    rule=max(feasible,key=lambda z:z['quality'])
    write('joint_selection.json',dict(gate=gate,rule=rule,options=options,gate_options=gates,
                    validation_points=len(d),validation_trade=int(y.sum()),dates=len(np.unique(d))))
    print('locked',gate,rule,flush=True)

def apply_copy(candidate,thresholds):
    key,p,cp=candidate;n=count(key)
    yes=((n==2)&(p>=thresholds[0]))|((n>=3)&(p>=thresholds[1]))
    return np.where(yes[:,None],cp,key),yes

def test():
    lock=json.loads((HERE/'joint_selection.json').read_text())
    a,proposals=predict('test');rule=lock['rule'];gate=lock['gate'];old=a['old_go']
    go=decide(a['gate_score'],a['joint_p'],gate['mix'],gate['threshold'])
    source=proposals[rule['name']];final,copied=apply_copy(source,rule['copy'])
    versions={'baseline':a['old']*old[:,None],'joint_native':a['joint_raw']*old[:,None],
        'joint_gate_only':a['old']*go[:,None],'joint_fields_fixed_gate':source[0]*old[:,None],
        'joint_before_copy':source[0]*go[:,None],'copy_with_fixed_gate':final*old[:,None],'final':final*go[:,None]}
    stats={};flags={}
    for n,k in versions.items():stats[n],flags[n]=summary(a,k)
    ci=paired(None,flags['baseline'],flags['final'],a['day'])
    np.savez_compressed(HERE/'joint_test_final.npz',pred=versions['final'],baseline=versions['baseline'],gold=a['gold'],day=a['day'])
    write('joint_test_results.json',dict(arms=stats,delta_ci95=ci,config=rule,gate=gate,used_copy=int((copied&go).sum())))
    print(stats['final']['stats'],flush=True)
if __name__=='__main__':{'lock':lock,'test':test}[sys.argv[1]]()

