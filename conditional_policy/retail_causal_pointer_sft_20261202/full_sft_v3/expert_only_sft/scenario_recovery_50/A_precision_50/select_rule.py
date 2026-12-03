"""Choose deployment parameters using only the later half of forward-validation dates."""
import itertools
import json
import numpy as np
import torch
from components import OUT, cache, write
from precision_policy import Engine, OLD_T

BASE=dict(gate="old",g_keep=0.,g_enter=0.,mix=0.,bias_single=0.,bias_pair=0.,assets=False,weight=False)

@torch.inference_mode()
def collect(e):
    raw=cache("forward")
    days=raw["days"]
    unique=days.unique().sort().values
    keep=torch.where(days>=unique[len(unique)//2])[0]
    pool={}
    def put(k,v):pool.setdefault(k,[]).append(v.cpu().numpy())
    for rows in keep.split(16):
        r={k:v[rows].flatten(0,1).cuda() for k,v in raw.items() if k!="days"}
        slot=torch.arange(78,device="cuda").repeat(len(rows))
        v=e.routing(r,slot)
        for k in ("score","gate","prior","count","single","f","s","byte"):put(k,v[k])
        put("slot",slot);put("n",r["count"]);put("order",r["order"].long()-1);put("label",r["byte"])
        one,f,s=e.asset_fields(r,v)
        for k,z in (("single_new",one),("f_new",f),("s_new",s)):put(k,z)
        put("digit_01",e.digits(r,v,v["f"],v["s"])[1])
        d0,d1=e.digits(r,v,f,s);put("digit_10",d0);put("digit_11",d1)
    return {k:np.concatenate(v) for k,v in pool.items()}

def gate_metrics(n,go):
    g=n>0;tp=np.sum(g&go)
    return dict(acc=float((go==g).mean()),recall=float(tp/g.sum()),precision=float(tp/max(1,go.sum())),
                f1=float(2*tp/(g.sum()+go.sum())))

def gate_arr(d,p):
    old=d["score"]>=OLD_T
    if p["gate"]=="old":return old
    return np.where(d["slot"]==0,old,d["gate"]>=np.where(old,p["g_keep"],p["g_enter"]))

def metrics(d,p,centers):
    go=gate_arr(d,p); opening=d["slot"]==0; n=d["n"]; multi=n>=2
    z=d["prior"]+p["mix"]*(d["count"]-d["prior"])
    z[:,0]+=p["bias_single"]; z[:,1]+=p["bias_pair"]
    count=np.where(opening[:,None],d["prior"],z).argmax(1)+1
    use=(~opening)&p["assets"]
    one=np.where(use,d["single_new"],d["single"])
    f=np.where(use,d["f_new"],d["f"]);s=np.where(use,d["s_new"],d["s"])
    field=("byte" if not p["assets"] and not p["weight"] else "digit_"+str(int(p["assets"]))+str(int(p["weight"])))
    bt=np.where(opening,d["byte"],d[field])
    a,b=d["order"].T
    hit_one=(n==1)&go&(count==1)&(one==a)
    pair=(n==2)&go&(count==2)
    direct=pair&(f==a)&(s==b);flip=pair&(f==b)&(s==a)
    exact=direct&(bt==d["label"])
    close=(direct|flip)&(np.abs(np.where(flip,1-centers[bt],centers[bt])-centers[d["label"]])<=.05)
    return dict(**gate_metrics(n,go),simple=float((hit_one.sum()+exact.sum())/np.sum((n==1)|(n==2))),
                pair=float(exact.sum()/np.sum(n==2)),single=float(hit_one.sum()/sum(n==1)),
                pair_support=float((direct|flip).sum()/np.sum(n==2)),pair_5pp=float(close.sum()/np.sum(n==2)),
                multi_recall=float(np.mean((go&(count>=2))[multi])),multi_output=float(np.mean(count[go]>=2)))

def calibrate():
    e=Engine(); d=collect(e);centers=e.base.old.centers.cpu().numpy()
    ref=metrics(d,BASE,centers); old=gate_metrics(d["n"],gate_arr(d,BASE))
    gates=[BASE]
    for enter in np.quantile(d["gate"],[.52,.59,.65,.70,.75,.80,.86,.9,.95]):
        for keep in [enter,enter-.5,enter-1.,enter-2.]:
            g=dict(BASE,gate="learned",g_keep=float(keep),g_enter=float(enter))
            m=gate_metrics(d["n"],gate_arr(d,g))
            if m["acc"]>=old["acc"]-.0025 and m["recall"]>=old["recall"]-.005:gates.append(g)
    gate=max(gates,key=lambda g:sum(gate_metrics(d["n"],gate_arr(d,g))[v] for v in ("acc","f1")))
    best=-1; result=None;checked=0
    for g in [BASE,gate]:
        for mix,b1,b2,a,w in itertools.product((0.,.5,1.),(0.,.4,.8,1.2,1.6,2.),(0.,.5,1.),(False,True),(False,True)):
            p=dict(g,mix=mix,bias_single=b1,bias_pair=b2,assets=a,weight=w)
            m=metrics(d,p,centers);checked+=1
            if m["simple"]+1e-10<ref["simple"] or m["single"]+1e-10<ref["single"]:
                continue
            if m["multi_recall"]<.85*ref["multi_recall"] or m["pair_support"]<.9*ref["pair_support"] or m["pair"]+1e-10<ref["pair"]:
                continue
            score=m["simple"]+.15*m["pair_support"]+.10*m["pair_5pp"]+.25*m["pair"]+.10*m["f1"]
            if score>best:
                best=score;result=dict(rule=p,validation=m,reference=ref,checked=0)
    assert result is not None
    result.update(checked=checked,points=len(d["n"]),protocol="first 30 forward dates select epoch; last 30 select decoder; unchanged opening; training 50 epochs each")
    write("lock.json",result);print(json.dumps(result),flush=True)
if __name__=="__main__":calibrate()

