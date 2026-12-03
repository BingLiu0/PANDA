"""Validation-only policy selection and locked test evaluation of the paired targets."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

from common import ROOT,FRONT,fit,read,load_policy,validation_dates
from train_simple import cache,targets,rules,details,grade,outputs
from specialist import SimpleHead
from memory import TraceHead,add_lags
from cadence import Cadence,get

HEADS=('direct','anchored','traces','trajectory','constrained')
GATES=('joint','head','pace','wide','event','value','average')
def restore_head(arm):
    sel=read(ROOT/arm/'selection.json');p=ROOT/arm/sel['checkpoint']
    assert fit.digest(p)==sel['sha256']
    sd=torch.load(p,weights_only=True,map_location='cpu')['model']
    g=sd['account.0.weight'].shape[1]-96; a=sd['market.0.weight'].shape[1]
    from trajectory_weight import TrajectoryWeight
    if arm=='constrained':
        from constrained import ConstraintHead
        m=ConstraintHead(g,a,sd['centers'])
    elif arm=='trajectory':m=TrajectoryWeight(g,a,sd['centers'])
    elif arm=='traces':m=TraceHead(g,a,sd['centers'])
    else:m=SimpleHead(g,a,sd['centers'],arm)
    m.load_state_dict(sd);return m.cuda().eval()

def restore_gate(arm,d):
    sel=read(ROOT/arm/'selection.json');p=ROOT/arm/sel['checkpoint']
    assert fit.digest(p)==sel['sha256']
    m=Cadence(d['glob'].shape[-1]).cuda()
    m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')['model'])
    return m.eval()

def bins(d):
    w=d['asset'][...,0];n=(w>1.e-8).sum(-1).clamp(1,3)-1
    # Opening decisions behave differently from decisions just after entering a position.
    slot=torch.arange(w.shape[1],device=w.device);age=d['age'][...,0]
    phase=(slot>0).long()+(slot>=6).long()+(slot>=60).long()
    return (n*12+phase[None]*3+(age>1).long()+(age>6).long()).cpu().numpy()

def offsets(g,a,bins,cal):
    off=np.zeros(36)
    for i in range(len(off)):
        sub=(bins[cal]==i);labels=a[cal][sub];values=g[cal][sub].astype(float)
        if not len(labels):continue
        # Penalized logistic calibration per causal state, shrink intercepts toward zero.
        for _ in range(9):
            pr=1/(1+np.exp(-(values+off[i]).clip(-35,35)))
            off[i]-=((pr-labels).sum()+40*off[i])/((pr*(1-pr)).sum()+40)
    return off

def old_output(split):
    front,threshold=load_policy(FRONT/'joint')
    data=fit.open_native(split,fit.Tape());out=[];keys=[]
    for ix in torch.arange(len(data),device='cuda').split(32):
        with torch.no_grad():g,k=front.predict_step_sequence(*data.batch(ix))
        out.append(g.cpu().numpy());keys.append(k.cpu().numpy())
    a=data.a.cpu().numpy().astype(bool);y=data.y.cpu().numpy()
    k=np.concatenate(keys);g=np.concatenate(out)
    return g,k,y,a,threshold

def old_metrics(g,k,y,a,t,idx):
    n=((y[...,0,None]//(12**np.arange(11)))%12>0).sum(-1)
    sig=g>=t;hit=(k==y).all(-1)&sig
    one=(n==1)&a&idx;two=(n==2)&a&idx
    return dict(accuracy=float((a==sig)[idx].mean()),simple_exact=float(hit[one|two].mean()),
                hits=int(hit[one|two].sum()),single_hits=int(hit[one].sum()),pair_hits=int(hit[two].sum()),
                simple=int((one|two).sum()),single=int(one.sum()),pair=int(two.sum()),trade_recall=float(sig[a&idx].mean()),
                fp=int((sig&~a&idx).sum()),tp=int((sig&a&idx).sum()),tn=int((~sig&~a&idx).sum()),fn=int((~sig&a&idx).sum()))

def bootstrap(details_):
    from numpy.random import default_rng
    x=np.array([details_[str(day)] for day in sorted(map(int,details_))])
    rng=default_rng(422);starts=rng.integers(len(x),size=(10000,(len(x)+4)//5,1))
    ids=((starts+np.arange(5))%len(x)).reshape(10000,-1)[:,:len(x)]
    den,hits,sim,codes=x[ids].sum(1).T
    return dict(action=np.quantile(hits/den,[.025,.975]).tolist(),simple=np.quantile(codes/sim,[.025,.975]).tolist())

def get_outputs(d,split):
    allplans={}
    for h in HEADS:
        if h=="traces":add_lags(d)
        allplans[h]=outputs(restore_head(h),d,oracle=True)
    from reused_decoder import evaluation
    from event import signals,EventGate,emission
    allplans["fixed_decoder"]=evaluation(split)
    gates={k:get(restore_gate(k,d),d,k)[0] for k in ('pace','wide')}
    signal=torch.cat([signals({k:v[i:i+128] for k,v in d.items()}) for i in range(0,len(d["action"]),128)])
    m=EventGate(signal.shape[-1]).cuda()
    se=read(ROOT/"event"/"selection.json");p=ROOT/"event"/se["checkpoint"]
    assert fit.digest(p)==se["sha256"]
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["model"])
    gates["event"]=emission(m,signal,d["native"][...,0],d["action"])[0]
    from value_gate import ValueGate
    vm=ValueGate(signal.shape[-1]).cuda()
    se=read(ROOT/"value"/"selection.json");p=ROOT/"value"/se["checkpoint"]
    assert fit.digest(p)==se["sha256"]
    vm.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["model"]);vm.eval()
    with torch.inference_mode():
        gates["value"]=torch.cat([vm(signal[i:i+128],d["native"][i:i+128,:,0])[...,0] for i in range(0,len(signal),128)]).cpu().numpy()
    gates["joint"]=d['native'][...,0].cpu().numpy()
    gates["average"]=(gates['wide']+gates['pace']+gates['joint'])/3
    return allplans,gates

def oracle_stats(ck,y):
    one=y[...,1]==1;pair=y[...,1]==2
    return dict(single_correct_given_size=int(ck[...,0][one].sum()),pair_first_given_size=int(ck[...,0][pair].sum()),
                pair_second_given_first=int(ck[...,1][pair].sum()),pair_byte_given_order=int(ck[...,2][pair].sum()),
                pair_byte_top5_given_order=int(ck[...,3][pair].sum()),single=int(one.sum()),pair=int(pair.sum()))

def select():
    d,days=cache('validation');y=targets(d);cal=validation_dates(days);ids=bins(d)
    plans,gates=get_outputs(d,"validation")
    # Calibrations are shared across heads; compare separate fixed validation dates.
    best=None;records=[]
    for h,(original,oracle) in plans.items():
        for gate_name in GATES:
            gate=original[...,0] if gate_name=='head' else gates[gate_name]
            for do_cal in (False,True):
                off=offsets(gate,y[...,0],ids,cal) if do_cal else np.zeros(36)
                out=original.copy();out[...,0]=gate+off[ids]
                candidates=rules(out[cal],y[cal])
                local=None
                for pk in sorted({(p['threshold'],p['mode'],p['bias']) for p in candidates}):
                    p=dict(threshold=pk[0],mode=pk[1],bias=pk[2])
                    rep=details(out[~cal],y[~cal],p)
                    z=(grade(rep),-abs(pk[2]))
                    if local is None or z>local[0]:local=(z,p,rep)
                _,p,v=local
                item=dict(head=h,gate=gate_name,state_calibration=do_cal,offsets=off.tolist(),
                          policy=p,confirmation=v,calibration=details(out[cal],y[cal],p),field_oracles=oracle_stats(oracle[~cal],y[~cal]))
                records.append(item)
                # Prefer the less elaborate option on equal confirmation metrics.
                key=(*grade(v),not do_cal,h!='traces')
                if best is None or key>best[0]:best=(key,item)
    g,k,truth,a,t=old_output('validation')
    ix=cal[:,None]&np.ones_like(a,bool);conf=~ix
    sc=g[ix];av=a[ix];ord_=np.argsort(-sc,kind="stable");end=np.r_[np.where(np.diff(sc[ord_])!=0)[0],len(ord_)-1]
    ac=(2*av[ord_].cumsum()[end]+(~av).sum()-end-1)/len(ord_)
    th=float(sc[ord_[end[ac.argmax()]]])
    weights={arm:read(ROOT/arm/'selection.json')['sha256'] for arm in (*HEADS,'pace','wide','event','value')}
    fit.write(ROOT/'validation_comparisons.json',records)
    fit.write(ROOT/'locked.json',dict(winner=best[1],old_native_threshold=t,old_recalibrated_threshold=th,
              old_confirmation=old_metrics(g,k,truth,a,t,conf),old_recalibrated_confirmation=old_metrics(g,k,truth,a,th,conf),
              hashes=weights))

def test():
    lock=read(ROOT/'locked.json');best=lock['winner']
    for arm,sha in lock['hashes'].items(): assert read(ROOT/arm/'selection.json')['sha256']==sha
    d,days=cache('test');y=targets(d);ids=bins(d);plans,gates=get_outputs(d,"test")
    oldg,k,truth,a,t=old_output('test');full=np.ones_like(a,bool)
    results=dict(previous=old_metrics(oldg,k,truth,a,t,full),previous_recalibrated=old_metrics(oldg,k,truth,a,lock['old_recalibrated_threshold'],full))
    confirm=read(ROOT/'validation_comparisons.json')
    for h in plans:
        v=max([row for row in confirm if row['head']==h],key=lambda row:(*grade(row['confirmation']),not row['state_calibration']))
        p=v['policy'];o,oracle=plans[h];out=o.copy()
        g=o[...,0] if v['gate']=='head' else gates[v['gate']]
        out[...,0]=g+np.array(v['offsets'])[ids]
        met=details(out,y,p,days)
        det=dict(metrics=met,ci95=bootstrap(met['by_day']),field_oracles=oracle_stats(oracle,y),recipe=v)
        results[h]=det
    # Compute primary independently even in a tie.
    h=best['head'];o,oracle=plans[h];out=o.copy()
    gate=o[...,0] if best['gate']=='head' else gates[best['gate']]
    out[...,0]=gate+np.array(best['offsets'])[ids];met=details(out,y,best['policy'],days)
    results['primary']=dict(metrics=met,ci95=bootstrap(met['by_day']),field_oracles=oracle_stats(oracle,y))
    fit.write(ROOT/'test.json',results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('select','test'));args=p.parse_args()
    torch.set_num_threads(2)
    if args.mode=='select':select()
    else:test()
