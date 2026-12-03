"""All-size portfolio policy with allocation SFT and an explicit history-availability check."""
import json
import numpy as np
import torch
from all_counts import DIR
from allocation_sft import restore,AD
from full_policy import FullPolicy,decoded
from components import fit
from precision_policy import OLD_T

def write(name,obj):(AD/name).write_text(json.dumps(obj,indent=2)+"\n")

class AllocationPolicy(FullPolicy):
    def __init__(self,settings=None):
        super().__init__()
        self.alloc=restore(self.front.native)
        self.settings=settings or json.loads((AD/"deploy.json").read_text())["selected"]
    def state(self,batch):
        score,v,e,c,t=self.parts(batch)
        past=c[:,self.front.native.width+18:].reshape(-1,6,20)
        have=((past[:,:,-1]<=64)&(past[:,:,:11].amax(2)>0)&(past[:,:,:11].amax(2)<=11)).any(1)
        # A new account and an account with no recent execution have no weight
        # transition to extrapolate. Reuse the pre-existing MAP structure there.
        # v['score'] recomputes the baseline gate from the same frozen inputs.
        return torch.where(have,score,v["score"]),v,e,c,t,have
    def get_size(self,v,c,have,blend):
        direct,old=self.probabilities(v,c)
        new=(blend*direct+(1-blend)*old).argmax(1)+1
        return torch.where(have,new,v["prior"].argmax(1)+1)
    @torch.inference_mode()
    def predict(self,batch):
        score,v,e,c,t,have=self.state(batch);go=score>=OLD_T
        shape=batch[1].shape[:2]
        result=torch.zeros((len(go),3),device=go.device,dtype=torch.long)
        if go.any():
            vv={k:a[go] for k,a in v.items()};cc=c[go];ee=e[go]
            n=self.get_size(vv,cc,have[go],self.settings["blend"])
            learned=torch.tensor(self.lock["trained"],device=c.device)[n-1]&have[go]
            key=self.make_codes(ee,cc,vv,n,learned)
            update=torch.tensor(self.settings["allocation"],device=c.device)[n-1]
            if update.any():key[update]=self.alloc.generate(ee[update],cc[update],key[update])
            result[go]=key
        return score.reshape(shape),go.reshape(shape),result.reshape(*shape,3)

@torch.inference_mode()
def lock():
    p=AllocationPolicy(dict(blend=1.,allocation=[True]*11))
    data=fit.open_native("validation",fit.Tape())
    dates=np.asarray(data.account_days);u=np.unique(dates)
    ids=np.flatnonzero(dates>=u[len(u)//2]);d={}
    for idx in np.array_split(ids,(len(ids)+23)//24):
        b=data.batch(torch.as_tensor(idx,device="cuda"));p.set_grid(idx,np.arange(78))
        sc,v,e,c,t,have=p.state(b);key=b[3].reshape(-1,3);g=key[:,0]>0;n=p.front.native.fields(key[g])[1]
        vv={k:x[g] for k,x in v.items()};cc=c[g];ee=e[g]
        direct,prior=p.probabilities(vv,cc)
        members=p.make_codes(ee,cc,vv,n,torch.tensor(p.lock["trained"],device=c.device)[n-1]&have[g])
        fixed=p.alloc.generate(ee,cc,members)
        for k,x in dict(gold=key[g],stock=members,fixed=fixed,go=sc[g]>=OLD_T,have=have[g],n=n,
                        direct=direct,prior=prior,base_n=vv["prior"].argmax(1)+1).items():
            d.setdefault(k,[]).append(x.cpu().numpy())
    d={k:np.concatenate(x) for k,x in d.items()};y=decoded(d["gold"]);n=d["n"]
    den=np.bincount(n,minlength=12)[1:]
    def utility(k):
        w=decoded(d[k]);sp=((w>0)==(y>0)).all(1);exact=(d[k]==d["gold"]).all(1)
        near=sp&(np.abs(y-w).max(1)<=.05+1e-8);distance=.5*np.abs(y-w).sum(1)
        return .30*exact+.25*sp+.25*near+.20*(1-distance)
    stock,adapt=utility("stock"),utility("fixed");gain=adapt-stock
    delta=np.bincount(n,weights=gain,minlength=12)[1:]
    use=(delta+15*gain[n>=2].mean())/(den+15)>0
    use[0]=False
    quality=np.where(use[n-1],adapt,stock)
    candidates=[]
    for blend in (0.,.25,.5,.75,1.):
        size=np.where(d["have"],(blend*d["direct"]+(1-blend)*d["prior"]).argmax(1)+1,d["base_n"])
        hits=(size==n)&d["go"]; by=np.bincount(n,weights=hits*quality,minlength=12)[1:]/np.maximum(1,den)
        candidates.append(dict(blend=blend,allocation=use.tolist(),score=float(.6*by[den>0].mean()+.4*np.mean(hits*quality))))
    chosen=max(candidates,key=lambda a:a["score"])
    write("deploy.json",dict(selected=chosen,candidates=candidates,net_gain_by_count=(delta/np.maximum(1,den)).tolist(),
                             validation_examples=den.tolist()))
    print(chosen,flush=True)
if __name__=="__main__":lock()

