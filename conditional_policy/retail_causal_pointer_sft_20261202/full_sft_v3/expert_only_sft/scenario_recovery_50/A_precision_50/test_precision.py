import json
import numpy as np
import torch
from components import OUT, PREVIOUS, fit, write
from precision_policy import PrecisionPolicy
from select_rule import BASE
from posterior_policy import PosteriorPolicy
from networks import decode_keys

def weights(k):
    keys,inv=np.unique(k.reshape(-1,3),axis=0,return_inverse=True)
    return decode_keys(keys)[inv.reshape(-1)]

def events(gold,pred,current):
    y=weights(gold);w=weights(pred)
    n=(y>0).sum(1);k=(w>0).sum(1)
    trade=n>0; emitted=k>0; both=trade&emitted
    strict=(pred==gold).all(1)&both
    single=n==1;pair=n==2;simple=single|pair;multi=n>=2
    support=((w>0)==(y>0)).all(1)&both
    approx=(np.abs(w-y).max(1)<=.05+1e-8)&support
    received=np.where(emitted[:,None],w,current)
    distance=.5*np.abs(received-y).sum(1)
    return dict(action=(trade==emitted,np.ones_like(trade)),trade_recall=(both,trade),
                trade_precision=(both,emitted),simple_exact=(strict&simple,simple),
                single_exact=(strict&single,single),pair_exact=(strict&pair,pair),
                all_trade_exact=(strict,trade),multi_output=(k>=2,emitted),
                count_exact=(both&(k==n),trade),conditional_count=(both&(k==n),both),
                multi_recall=((k>=2)&multi,multi),multi_support=(support&multi,multi),
                pair_support=(support&pair,pair),pair_near=(approx&pair,pair),
                simple_near=(approx&simple,simple),
                trade_allocation_error=(distance*trade,trade))

@torch.inference_mode()
def main():
    config=json.loads((OUT/"lock.json").read_text())["rule"]
    pol=PrecisionPolicy(config);ref=PosteriorPolicy("map")
    data=fit.open_native("test",fit.Tape())
    gold=[];current=[]
    steps=np.arange(78)
    arms=dict(map=BASE,gate=dict(BASE,gate=config["gate"],g_keep=config["g_keep"],g_enter=config["g_enter"]),
              size=dict(config,assets=False,weight=False),precision=config)
    out={k:[] for k in arms}
    for ix in torch.arange(len(data),device="cuda").split(24):
        b=data.batch(ix); gold.append(b[3].cpu().numpy());current.append(b[1].cpu().numpy())
        ids=ix.cpu().numpy()
        ref.set_grid(ids,steps);old=ref.predict(b)[2].cpu().numpy()
        pol.set_grid(ids,steps)
        for name,rule in arms.items():
            if name=="map":
                code=old
            else:
                pol.rule=rule
                code=pol.predict(b)[2].cpu().numpy()
                np.testing.assert_array_equal(code[:,0],old[:,0])
            out[name].append(code)
    gold=np.concatenate(gold).reshape(-1,3)
    current=np.concatenate(current).reshape(-1,11)
    days=np.repeat(np.asarray(data.account_days),78)
    dates,inv=np.unique(days,return_inverse=True)
    summary={}; grouped={}
    for name,chunks in out.items():
        pred=np.concatenate(chunks).reshape(-1,3)
        metrics=events(gold,pred,current);grouped[name]={};measured={}
        for key,(hit,den) in metrics.items():
            num=np.bincount(inv,weights=hit,minlength=len(dates))
            count=np.bincount(inv,weights=den,minlength=len(dates))
            grouped[name][key]=np.stack([num,count])
            measured[key]=dict(value=float(num.sum()/max(count.sum(),1)),numerator=float(num.sum()),denominator=int(count.sum()))
        measured["output_counts"]=np.bincount((weights(pred)>0).sum(1),minlength=7).tolist()
        summary[name]=measured
    ref_measured=json.loads((PREVIOUS/"map/teacher_test.json").read_text())["new"]
    assert abs(ref_measured["correct_simple_code"]-summary["map"]["simple_exact"]["value"])<1e-10
    assert abs(ref_measured["multi_support_exact_given_expert_multi"]-summary["map"]["multi_support"]["value"])<1e-10
    reps=np.random.default_rng(31821).integers(len(dates),size=(3000,len(dates)))
    ci={}
    for key,base in grouped["map"].items():
        def ratio(x):
            sample=x[:,reps].sum(2);return sample[0]/np.maximum(sample[1],1)
        diff=ratio(grouped["precision"][key])-ratio(base)
        ci[key]=np.quantile(diff,[.025,.975]).tolist()
    write("teacher_metrics.json",dict(test_dates=len(dates),points=len(days),results=summary,paired_date_delta_ci95=ci))
    np.savez_compressed(OUT/"teacher_predictions.npz",gold=gold,dates=days,**{k:np.concatenate(v) for k,v in out.items()})
    print({k:{f:round(x[f]["value"],5) for f in ("action","trade_recall","single_exact","pair_exact","simple_exact","pair_support","pair_near","multi_support")} for k,x in summary.items()},flush=True)
if __name__=="__main__":main()

