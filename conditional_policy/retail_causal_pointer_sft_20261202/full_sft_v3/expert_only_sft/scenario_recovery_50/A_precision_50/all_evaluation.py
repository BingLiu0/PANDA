import json
import sys
import numpy as np
import torch
from all_counts import DIR,write
from full_policy import FullPolicy,decoded
from components import OUT,PREVIOUS,fit
from precision_policy import PrecisionPolicy
from posterior_policy import PosteriorPolicy
from test_precision import events
from backtest import runner
from extras import replay
from account_days import measure

def grid(p,t,n):p.set_grid(np.arange(n),[t])

def breakdown(gold,pred,current):
    w=decoded(pred); y=decoded(gold); go=pred[:,0]!=0
    n=(y>0).sum(1);k=(w>0).sum(1)
    assert np.isfinite(w).all() and w.min()>=0
    np.testing.assert_allclose(w[go].sum(1),1,atol=3e-6)
    all_support=((y>0)==(w>0)).all(1)
    close=all_support&(np.abs(w-y).max(1)<=.05+1e-8)
    exact=(gold==pred).all(1)
    applied=np.where(go[:,None],w,current)
    error=.5*np.abs(applied-y).sum(1)
    table=[];conf=np.zeros((12,12),int);np.add.at(conf,(n,k),1)
    for j in range(12):
        mask=n==j; num=int(mask.sum())
        row=dict(components=j,labels=num,predicted=int((k==j).sum()),triggered=int(go[mask].sum()),
                 correct_count=int((k[mask]==j).sum()),support=int(all_support[mask].sum()),
                 near_5pp=int(close[mask].sum()),exact=int(exact[mask].sum()),
                 mean_allocation_tv=float(error[mask].mean()) if j and num else None)
        table.append(row)
    return table,conf.tolist()

@torch.inference_mode()
def evaluate():
    data=fit.open_native("test",fit.Tape())
    ref=PosteriorPolicy("map");p=FullPolicy()
    arms=["map","direct","selected"]
    out={name:[] for name in arms};gold=[];cur=[];stress=[]
    axis=np.arange(78)
    for ix in torch.arange(len(data),device="cuda").split(24):
        b=data.batch(ix);ids=ix.cpu().numpy()
        gold.append(b[3].cpu().numpy());cur.append(b[1].cpu().numpy())
        ref.set_grid(ids,axis);p.set_grid(ids,axis)
        out["map"].append(ref.predict(b)[2].cpu().numpy())
        for mode in arms[1:]:
            p.mode=mode
            out[mode].append(p.predict(b)[2].cpu().numpy())
        if not stress:
            _,v,e,c,t=p.parts(b);ii=torch.arange(32,device=e.device)*11
            vv={k:val[ii] for k,val in v.items()}
            for j in range(1,12):
                n=torch.full((len(ii),),j,device=e.device,dtype=torch.long)
                key=p.make_codes(e[ii],c[ii],vv,n,torch.ones_like(n,dtype=torch.bool))
                declared=p.front.native.fields(key)[1]
                assert (declared==j).all()
                w=decoded(key.cpu().numpy())
                assert np.isfinite(w).all() and w.min()>=0
                np.testing.assert_allclose(w.sum(1),1,atol=3e-6)
                stress.append(dict(forced=j,legal=int(len(w)),positive_count_matched=int(((w>0).sum(1)==j).sum())))
    gold=np.concatenate(gold).reshape(-1,3);cur=np.concatenate(cur).reshape(-1,11)
    dates,inv=np.unique(np.repeat(np.asarray(data.account_days),78),return_inverse=True)
    res={};gr={}
    for name in arms:
        pred=np.concatenate(out[name]).reshape(-1,3)
        gr[name]={};stats={}
        for key,(yes,den) in events(gold,pred,cur).items():
            a=np.bincount(inv,weights=yes);b=np.bincount(inv,weights=den)
            gr[name][key]=np.stack([a,b]);stats[key]=float(a.sum()/max(b.sum(),1))
        table,conf=breakdown(gold,pred,cur)
        for key in ("correct_count","support","exact","near_5pp"):
            supported=[r for r in table[1:] if r["labels"]]
            stats["macro_"+key]=float(np.mean([r[key]/r["labels"] for r in supported]))
        res[name]=dict(stats=stats,table=table,confusion=conf)
    rng=np.random.default_rng(1084)
    reps=((rng.integers(len(dates),size=(2500,(len(dates)+4)//5,1))+np.arange(5))%len(dates)).reshape(2500,-1)[:,:len(dates)]
    ci={}
    for k in gr["map"]:
        def ratio(v):
            s=v[:,reps].sum(2);return s[0]/np.maximum(1,s[1])
        ci[k]=np.quantile(ratio(gr["selected"][k])-ratio(gr["map"][k]),[.025,.975]).tolist()
    write("test.json",dict(days=len(dates),points=len(gold),methods=res,paired_5date_block_ci95=ci,
                         forced_count_smoke=stress))
    np.savez_compressed(DIR/"test_decisions.npz",gold=gold,dates=dates[inv],**{k:np.concatenate(v) for k,v in out.items()})
    print(res["selected"],flush=True)

class DayFull(FullPolicy):
    def one(self,market,weights,hist,slot,empty=False):
        self.set_grid(np.arange(len(weights)),[slot]);return super().one(market,weights,hist,slot,empty)

@torch.inference_mode()
def day():
    tape=fit.Tape();d=fit.open_native("test",tape)
    output=replay.simulate(DayFull(),d,tape.panel,"natural",np.arange(len(d)),np.full(len(d),-1))
    write("day.json",measure(output));print(measure(output),flush=True)

@torch.inference_mode()
def full():
    factory=lambda _:FullPolicy()
    runner.main(policy_factory=factory,output_dir=DIR,code_dtype="i8",set_grid=grid)
    run=json.loads((DIR/"run.json").read_text())
    run["arm"]="A_precision_50/all_counts"
    run["base_checkpoint_sha256"]=run.pop("sha256")
    run["dependencies"]={k:fit.digest(DIR/k) for k in ("deployment.json","calibration.json","best.pt")}
    write("run.json",run)
    import audit_result
    audit_result.HERE=OUT
    audit_result.audit("all_counts")
    from verify_policy import main
    main(policy_factory=factory,folder=DIR,set_grid=lambda p,ids,steps:p.set_grid(ids,steps))

if __name__=="__main__":
    {"test":evaluate,"day":day,"full":full}[sys.argv[1]]()

