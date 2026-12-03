"""Teacher supervision of count, ordered members and all active native RVQ stages."""
from pathlib import Path
import csv
import json
import torch
from torch import nn
from torch.nn import functional as F
from components import OUT, FrozenA, fit, dense, anneal, load_pt
from networks import decode_keys
import numpy as np

DIR=OUT/"all_counts"
DIR.mkdir(exist_ok=True)
SEED=73042

class AllDecoder(nn.Module):
    def __init__(self,native):
        super().__init__()
        self.native=native
        self.native.requires_grad_(False)
        # Freeze the feature extractor, update only adapters and native field heads.
        named=("code_context_adapter","code_asset_adapter","gap_adapter","rvq_adapter","member","allocation",
               "pointer_query","pointer_keys","order_hidden","byte_output")
        for name in named:getattr(native,name).requires_grad_(True)
        self.count_net=dense(native.width+11+7+6,96,11,.15)
        nn.init.zeros_(self.count_net[-1].weight)
        nn.init.zeros_(self.count_net[-1].bias)

    def count_logits(self,c):
        n=self.native;raw=c[:,:n.width]
        w=c[:,n.width+7:n.width+18]
        front=c[:,n.width:n.width+7]
        hist=c[:,n.width+18:].reshape(-1,6,20)
        size=(hist[:,:,:11]>0).sum(2)/11
        size=torch.where(hist[:,:,-1]<=64,size,0)
        obs=torch.cat([raw,w.sort(descending=True).values,front,size],1)
        return n.count(raw+n.code_context_adapter(raw))+self.count_net(obs)

    def loss(self,e,c,k,w,weights):
        e,c=e.float(),c.float()
        z=self.count_logits(c)
        terms=self.native._generate(e,c,labels=k,weights=w.float(),count_logits_override=z)
        size=terms["size"]; wt=weights[size]
        # Normalize supervised fields per portfolio before balancing by prevalence.
        order=terms["order"]/size
        shape=terms["shape"]/terms["stages"].clamp_min(1)
        per=terms["count"]+order+shape+.45*terms["membership"]+.65*terms["weight"]+.35*terms["ordered_weight"]
        return (wt*per).sum()/wt.sum(),per,size

    def state(self):
        return {name:p.detach().cpu() for name,p in self.named_parameters() if p.requires_grad}

    @torch.inference_mode()
    def generate(self,e,c,shift):
        z=self.count_logits(c)
        size=(z+shift).argmax(1)+1
        return self.native._generate(e,c,count_logits_override=F.one_hot(size-1,11).float())

def write(name,obj):
    (DIR/name).write_text(json.dumps(obj,indent=2)+"\n")

@torch.inference_mode()
def prepare(name):
    torch.set_num_threads(1)
    front=FrozenA().policy.front
    d=fit.open_native(name,fit.Tape())
    lists={}
    for ix in torch.arange(len(d),device="cuda").split(32):
        b=d.batch(ix)
        e,c=front.native.sequence(*b)
        trade=b[2].bool()
        for key,val in dict(e=e[trade].half(),c=c[trade].half(),key=b[3][trade],w=b[4][trade],
                            day=torch.as_tensor(d.account_days,device="cuda")[ix,None].expand_as(trade)[trade]).items():
            lists.setdefault(key,[]).append(val.cpu())
    data={k:torch.cat(v) for k,v in lists.items()}
    order,n,_=front.native.fields(data["key"].cuda())
    np.testing.assert_array_equal((data["w"]>0).sum(1).numpy(),n.cpu().numpy())
    idx=np.random.default_rng(73042).choice(len(n),min(500,len(n)),replace=False)
    np.testing.assert_allclose(decode_keys(data["key"][idx].numpy()),data["w"][idx].numpy(),atol=2e-6)
    torch.save(data,DIR/(name+".pt"))
    print(name,len(n),torch.bincount(n,minlength=12).tolist(),flush=True)

def read(split):return {k:v.cuda() for k,v in load_pt(DIR/(split+".pt")).items()}

def batch_loss(model,d,ix,w):
    return model.loss(d["e"][ix],d["c"][ix],d["key"][ix],d["w"][ix],w)

def train():
    torch.set_num_threads(1);torch.manual_seed(SEED)
    m=AllDecoder(FrozenA().policy.front.native).cuda()
    d,v=read("train"),read("validation")
    days=v["day"].unique().sort().values;fit_mask=v["day"]<days[len(days)//2]
    assert not torch.isin(d["day"].unique(),days).any()
    _,n,_=m.native.fields(d["key"])
    freq=torch.bincount(n,minlength=12)
    wt=(freq[n].float().median()/freq.clamp_min(1)).sqrt().clamp(.5,5.)
    write("training.json",dict(counts=freq.tolist(),class_weights=wt.tolist(),epochs=50,
        train_dates=int(len(d["day"].unique())),validation_dates=int(len(days)),seed=SEED,
        trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)))
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.00035,weight_decay=.035)
    best=float("inf");valid_ix=torch.where(fit_mask)[0]
    with (DIR/"loss.csv").open("w") as fp:
        out=csv.writer(fp);out.writerow(["epoch","train_weighted","val_weighted","val_macro_seen_counts"])
        for ep in range(1,51):
            m.train();anneal(opt,ep,.00035);total=0.;den=0.
            for ix in torch.randperm(len(n),device="cuda").split(1024):
                loss,per,nn_=batch_loss(m,d,ix,wt)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                total+=(per.detach()*wt[nn_]).sum();den+=wt[nn_].sum()
            m.eval();nums=torch.zeros(12,device="cuda");dens=torch.zeros_like(nums)
            with torch.no_grad():
                for ix in valid_ix.split(1024):
                    _,per,ns=batch_loss(m,v,ix,wt)
                    nums.scatter_add_(0,ns,per);dens+=torch.bincount(ns,minlength=12)
            seen=dens>0;macro=float((nums[seen]/dens[seen]).mean())
            val=float((nums*wt).sum()/(dens*wt).sum())
            out.writerow([ep,float(total/den),val,macro]);fp.flush()
            if macro<best:
                best=macro;torch.save(m.state(),DIR/"best.pt")
                write("epoch.json",dict(epoch=ep,macro=macro,weighted_validation=val))
            if ep in (1,10,25,50):print(ep,float(total/den),val,macro,flush=True)

def restore(native):
    m=AllDecoder(native).cuda().eval()
    ck=load_pt(DIR/"best.pt")
    assert set(ck)==set(m.state())
    m.load_state_dict(ck,strict=False)
    return m

@torch.inference_mode()
def calibrate():
    torch.set_num_threads(1)
    m=restore(FrozenA().policy.front.native); v=read("validation")
    days=v["day"].unique().sort().values; mask=v["day"]>=days[len(days)//2]
    _,true,_=m.native.fields(v["key"][mask])
    preds=torch.cat([m.count_logits(v["c"][ix].float()) for ix in torch.where(mask)[0].split(2048)])
    freq=torch.tensor(json.loads((DIR/"training.json").read_text())["counts"][1:],device="cuda").float()
    logprior=(freq.clamp_min(1)/freq.sum()).log()
    stats=[]
    for coeff in (-.5,-.25,0.,.25,.5,.75,1.):
        # Loss is partly class-balanced; tune residual prior correction on validation only.
        shift=coeff*logprior
        # Classes absent in training use the frozen prior at inference; do not boost absent labels.
        shift=torch.where(freq>0,shift-shift[freq>0].mean(),0.)
        chosen=(preds+shift).argmax(1)+1
        counts=torch.bincount(true,minlength=12)[1:]
        hits=torch.bincount(true[true==chosen],minlength=12)[1:]
        recall=(hits/counts.clamp_min(1))[counts>0].mean()
        correct=float((true==chosen).float().mean())
        stats.append(dict(score=.55*float(recall)+.45*correct,macro=float(recall),micro=correct,
                          coefficient=coeff,shift=shift.tolist(),hits=hits.tolist(),labels=counts.tolist()))
    chosen=max(stats,key=lambda item:item["score"])
    write("calibration.json",dict(selected=chosen,candidates=stats));print(chosen,flush=True)

if __name__=="__main__":
    import sys
    if sys.argv[1]=="prepare":prepare(sys.argv[2])
    elif sys.argv[1]=="train":train();calibrate()

