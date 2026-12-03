import json
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from components import (OUT, Router, AssetHead, ByteHead, Prior, FrozenA, route_input,
                        pointer_prior, weight_inputs, restore)
from extras import replay
import inference

OLD_T = .08324527740478516

class Engine:
    def __init__(self):
        self.base=FrozenA()
        self.prior=Prior()
        self.route=restore(Router(),"router")
        self.assets=restore(AssetHead(),"assets")
        self.byte=restore(ByteHead(self.base.old.centers, self.base.old.stable_code),"weight")

    def routing(self,r,slot):
        x,score,_,single,f,s,q,ctx,h=self.base.base(r)
        z=route_input(x.half(),r["asset"],slot).half().float()
        prior=self.prior.logp(x.half(),slot)
        gate,count=self.route(z,prior.half().float())
        return dict(z=z,score=score,gate=gate,prior=prior,count=count,single=single,
                    f=f,s=s,byte=q.argmax(1),ctx=ctx,h=h)

    def asset_fields(self,r,v):
        one,pair=pointer_prior(self.base.old,v["h"])
        one,joint=self.assets(v["z"],r["asset"],one.half(),pair.half())
        ordered=joint.flatten(1).argmax(1)
        return one.argmax(1),ordered//11,ordered%11

    def digits(self,r,v,f,s):
        bx,an,old=weight_inputs(self.base,r,v["ctx"],v["h"],f,s)
        return old.argmax(1),self.byte(bx.half(),an,old.half()).argmax(1)

def decision(score,gate,slot,rule):
    if rule["gate"]=="old":return score
    keep,enter=rule["g_keep"],rule["g_enter"]
    boundary=torch.where(score>=OLD_T,keep,enter)
    return torch.where(slot==0,score,OLD_T+gate-boundary)

def size_logits(prior,count,slot,rule):
    logp=prior+(count-prior)*rule["mix"]
    logp=logp.clone()
    logp[:,0]+=rule["bias_single"]
    logp[:,1]+=rule["bias_pair"]
    return torch.where(slot[:,None]==0,prior,logp)

class PrecisionPolicy(replay.Policy):
    def __init__(self,rule=None):
        self.arm="precision"
        self.engine=Engine()
        self.old=self.engine.base.policy
        self.front=self.old.front
        self.rule=rule or json.loads((OUT/"lock.json").read_text())["rule"]
        self.steps=None

    def set_grid(self,ids,steps):
        self.steps=np.asarray(steps)%78
        self.num_accounts=len(ids)

    @torch.inference_mode()
    def predict(self,batch):
        saved={}
        original_capture=inference.capture
        original_inputs=self.front.inputs
        def inputs(args):
            out=original_inputs(args)
            saved["assets"],saved["context"]=out[:2]
            return out
        def capture(front,args):
            saved["raw"]=original_capture(front,args)
            return saved["raw"]
        with patch.object(self.front,"inputs",side_effect=inputs),patch.object(inference,"capture",capture):
            old_score,old_go,old_codes=self.old.sequence(*batch)
        if self.rule["gate"]=="old" and not old_go.any():
            return old_score,old_go,old_codes
        shape=old_score.shape
        assert self.steps is not None and shape==(self.num_accounts,len(self.steps))
        slot=torch.as_tensor(self.steps,device=old_score.device).expand(shape).flatten()
        raw={k:v.flatten(0,1) for k,v in saved["raw"].items()}
        v=self.engine.routing(raw,slot)
        score=decision(old_score.flatten(),v["gate"],slot,self.rule)
        go=score>=OLD_T
        idx=go.nonzero().flatten()
        code=torch.zeros((len(go),3),device=go.device,dtype=torch.long)
        if len(idx):
            size=size_logits(v["prior"][idx],v["count"][idx],slot[idx],self.rule).argmax(1)+1
            single=v["single"][idx].clone();f=v["f"][idx].clone();s=v["s"][idx].clone()
            digit=v["byte"][idx].clone()
            def subset(d,ii):return {k:t[ii] for k,t in d.items()}
            used=(slot[idx]!=0)&(size<=2)
            if self.rule["assets"] and used.any():
                sub=idx[used]
                single[used],f[used],s[used]=self.engine.asset_fields(subset(raw,sub),subset(v,sub))
            dual=(size==2)&used
            if (self.rule["assets"] or self.rule["weight"]) and dual.any():
                sub=idx[dual]
                result=self.engine.digits(subset(raw,sub),subset(v,sub),f[dual],s[dual])
                digit[dual]=result[int(self.rule["weight"])]
            code[idx,0]=torch.where(size==2,f+1+12*(s+1),single+1)
            code[idx,1]=torch.where(size==2,digit,0)
            complex_=size>=3
            if complex_.any():
                sub=idx[complex_]
                code[sub]=self.front.native._generate(saved["assets"].flatten(0,1)[sub],
                    saved["context"].flatten(0,1)[sub],count_logits_override=F.one_hot(size[complex_]-1,11).float())
        return score.reshape(shape),go.reshape(shape),code.reshape(*shape,3)

