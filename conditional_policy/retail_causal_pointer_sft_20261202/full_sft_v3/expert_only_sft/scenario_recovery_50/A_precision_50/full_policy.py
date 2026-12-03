"""All-cardinality inference and validation-only selection of the count and field decoders."""
import copy
import json
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from all_counts import DIR,restore,write
from components import OUT,fit
from precision_policy import PrecisionPolicy,decision,OLD_T
from networks import decode_keys
import inference

class FullPolicy(PrecisionPolicy):
    def __init__(self,mode="selected",lock=None):
        super().__init__()
        self.head=restore(copy.deepcopy(self.front.native))
        self.mode=mode
        self.shift=torch.tensor(json.loads((DIR/"calibration.json").read_text())["selected"]["shift"],device="cuda")
        self.lock=lock or json.loads((DIR/"deployment.json").read_text())["selected"]
    def parts(self,batch):
        saved={}
        prior_inputs=self.front.inputs;prior_capture=inference.capture
        def wrap_inputs(args):
            out=prior_inputs(args);saved["e"],saved["c"]=out[:2];return out
        def wrap_capture(front,args):
            saved["r"]=prior_capture(front,args);return saved["r"]
        with patch.object(self.front,"inputs",side_effect=wrap_inputs),patch.object(inference,"capture",wrap_capture):
            old,_,_=self.old.sequence(*batch)
        shape=old.shape
        assert shape==(self.num_accounts,len(self.steps))
        slot=torch.as_tensor(self.steps,device=old.device).expand(shape).flatten()
        r={k:v.flatten(0,1) for k,v in saved["r"].items()}
        v=self.engine.routing(r,slot)
        score=decision(old.flatten(),v["gate"],slot,self.rule)
        return score, v, saved["e"].flatten(0,1),saved["c"].flatten(0,1),slot

    def probabilities(self,v,c):
        direct=(self.head.count_logits(c)+self.shift).softmax(1)
        # The previous head had six slots. Preserve the new model's probability
        # mass for counts 7..11 even in the blend.
        prev=torch.cat([v["prior"].exp()*(1-direct[:,6:].sum(1,keepdim=True)),direct[:,6:]],1)
        return direct,prev

    def make_codes(self,e,c,v,size,trained):
        code=torch.zeros((len(size),3),device=c.device,dtype=torch.long)
        ids=torch.where(trained)[0]
        if len(ids):
            code[ids]=self.head.native._generate(e[ids],c[ids],count_logits_override=F.one_hot(size[ids]-1,11).float())
        old=~trained
        solo=old&(size==1);code[solo,0]=v["single"][solo]+1
        pair=old&(size==2);code[pair,0]=v["f"][pair]+1+12*(v["s"][pair]+1);code[pair,1]=v["byte"][pair]
        more=old&(size>=3)
        if more.any():code[more]=self.front.native._generate(e[more],c[more],count_logits_override=F.one_hot(size[more]-1,11).float())
        return code

    @torch.inference_mode()
    def predict(self,batch):
        score,v,e,c,t=self.parts(batch)
        go=score>=OLD_T
        shape=batch[1].shape[:2]
        code=torch.zeros((*shape,3),device=score.device,dtype=torch.long)
        if go.any():
            vv={k:a[go] for k,a in v.items()}
            direct,prev=self.probabilities(vv,c[go])
            mix=1. if self.mode=="direct" else self.lock["blend"]
            size=(mix*direct+(1-mix)*prev).argmax(1)+1
            active=torch.ones_like(size,dtype=torch.bool) if self.mode=="direct" else torch.tensor(self.lock["trained"],device=c.device)[size-1]
            code.view(-1,3)[go]=self.make_codes(e[go],c[go],vv,size,active)
        return score.reshape(shape),go.reshape(shape),code

def decoded(code):
    keys,inv=np.unique(code.reshape(-1,3),axis=0,return_inverse=True)
    return decode_keys(keys)[inv.reshape(-1)]

@torch.inference_mode()
def select():
    policy=FullPolicy(lock={"blend":1.,"trained":[True]*11})
    data=fit.open_native("validation",fit.Tape())
    dates=np.asarray(data.account_days)
    unique=np.unique(dates);ids=np.flatnonzero(dates>=unique[len(unique)//2])
    values={}
    def add(k,v):
        if torch.is_tensor(v):v=v.cpu().numpy()
        values.setdefault(k,[]).append(v)
    for indices in np.array_split(ids,max(1,(len(ids)+23)//24)):
        b=data.batch(torch.as_tensor(indices,device="cuda"));policy.set_grid(indices,np.arange(78))
        score,v,e,c,t=policy.parts(b);gold=b[3].reshape(-1,3);g=gold[:,0]>0
        n=policy.front.native.fields(gold[g])[1]
        sub={k:v0[g] for k,v0 in v.items()}
        direct,prev=policy.probabilities(sub,c[g])
        new=policy.make_codes(e[g],c[g],sub,n,torch.ones_like(n,dtype=torch.bool))
        old=policy.make_codes(e[g],c[g],sub,n,torch.zeros_like(n,dtype=torch.bool))
        for k,x in dict(direct=direct,prev=prev,new=new,old=old,gold=gold[g],go=score[g]>=OLD_T,n=n).items():add(k,x)
    d={k:np.concatenate(v) for k,v in values.items()}; y=decoded(d["gold"]);n=d["n"]
    den=np.bincount(n,minlength=12)[1:];supported=den>0
    scores=[];details=[]
    for method in ["old","new"]:
        w=decoded(d[method]);support=((w>0)==(y>0)).all(1)
        exact=(d[method]==d["gold"]).all(1)
        close=support&(np.abs(w-y).max(1)<=.05+1e-8)
        tv=.5*np.abs(w-y).sum(1)
        utility=.25*exact+.35*support+.20*close+.20*(1-tv)
        scores.append(utility)
        details.append(dict(exact=int(exact.sum()),support=int(support.sum()),mean_tv=float(tv.mean())))
    diff=scores[1]-scores[0]
    delta=np.bincount(n,weights=diff,minlength=12)[1:]
    # Shrink the small per-count validation samples toward pooled mean gain.
    trained=(delta+20*diff.mean())/(den+20)>0
    trained[~supported]=True
    per=np.where(trained[n-1],scores[1],scores[0]);proposals=[]
    for mix in (.25,.5,.75,1.):
        size=(mix*d["direct"]+(1-mix)*d["prev"]).argmax(1)+1
        correct=(size==n)&d["go"]
        by=np.bincount(n,weights=correct*per,minlength=12)[1:]/np.maximum(den,1)
        metric=.60*by[supported].mean()+.40*(per*correct).mean()
        proposals.append(dict(blend=mix,score=float(metric),trained=trained.tolist()))
    cfg=max(proposals,key=lambda v:v["score"])
    write("deployment.json",dict(selected=cfg,calibration_counts=den.tolist(),branches=details,
                                validation_end_to_end=proposals,net_quality_gain_if_count_known=(delta/np.maximum(den,1)).tolist()))
    print("LOCK",cfg,flush=True)
if __name__=="__main__":select()

