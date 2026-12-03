"""SFT-only caches: causal features for each expert prefix, plus separate targets."""
from pathlib import Path
import sys
import os
import json
import torch
import numpy as np
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from allocation_policy import AllocationPolicy
from components import fit, load_pt
from precision_policy import OLD_T

def write(path, data):
    (HERE/path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')

def features(policy, batch, outputs):
    score, v, e, c, slot, have = outputs
    market, current, actions, keys, targets = batch
    b,t = actions.shape
    clock = torch.arange(t,device=c.device)
    lag = clock[:, None]-clock[None, :]
    eligible = (lag>0)&(lag<=64)
    diff = torch.where(eligible[None] & actions[:,None].bool(),lag[None],65)
    dist, idx = diff.topk(min(3,t),dim=-1,largest=False,sorted=True)
    rows = torch.arange(b,device=c.device)[:,None,None]
    h = torch.where((dist<=64)[...,None],targets[rows,idx],0.)
    histkey = torch.where((dist<=64)[...,None],keys[rows,idx],0)
    if t<3:
        h=F.pad(h,(0,0,0,3-t)); histkey=F.pad(histkey,(0,0,0,3-t))
        dist=F.pad(dist,(0,3-t),value=65)
    past=h.flatten(0,1).transpose(1,2)
    dist=dist.flatten(0,1)
    w=current.flatten(0,1)
    mkt=market[...,:11]
    avgref= mkt.cumsum(1)
    prefix=F.pad(avgref,(0,0,0,0,1,0))
    mean=(prefix[:,clock+1]-prefix[:,(clock-5).clamp_min(0)])/((clock+1).clamp_max(6)[None,:,None,None])
    local_market=F.pad(torch.cat([mkt,mean],-1),(0,0,0,1)).flatten(0,1)
    raw=c[:,:policy.front.native.width]
    n=policy.front.native
    mem,alloc=n.auxiliary_logits(e+n.code_asset_adapter(e),raw+n.code_context_adapter(raw))
    cash=torch.zeros_like(w);cash[:,-1]=1
    scores=torch.stack([w,(w>0).float(),cash,w.sqrt(),mem.clamp(-16,16)/4,alloc.clamp(-16,16)/4],-1)
    local=torch.cat([scores,past,(past>0).float(),local_market],-1)
    direct,prev=policy.probabilities(v,c)
    global_x=torch.cat([score[:,None].clamp(-8,8),((slot/77.)[:,None]),dist.float()/65,have[:,None],
                        direct,prev,w.sort(descending=True).values,w[:,-1:],v["z"][:,80:88].clamp(-12,12)],1)
    return local,global_x,histkey.flatten(0,1),w

@torch.inference_mode()
def prepare(split):
    torch.set_num_threads(1)
    pol=AllocationPolicy()
    data=fit.open_native(split,fit.Tape())
    chunks={}
    for ids in torch.arange(len(data),device='cuda').split(24):
        b=data.batch(ids);pol.set_grid(ids.cpu().numpy(),np.arange(78))
        st=pol.state(b)
        x,g,h,w=features(pol,b,st)
        score,v,e,c,t,have=st
        pred=torch.zeros_like(b[3]).reshape(-1,3);go=score>=OLD_T
        if go.any():
            sub={k:a[go] for k,a in v.items()}
            size=pol.get_size(sub,c[go],have[go],pol.settings['blend'])
            active=torch.as_tensor(pol.lock['trained'],device=c.device)[size-1]&have[go]
            out=pol.make_codes(e[go],c[go],sub,size,active)
            update=torch.as_tensor(pol.settings['allocation'],device=c.device)[size-1]
            if update.any():out[update]=pol.alloc.generate(e[go][update],c[go][update],out[update])
            pred[go]=out
        n=len(ids)*78
        parts=dict(x=x.half(),g=g.half(),prev=h,cur=w,gold=b[3].reshape(n,3),w=b[4].reshape(n,11),
                   base=pred,score=score,day=torch.as_tensor(data.account_days,device=c.device)[ids].repeat_interleave(78))
        for key,value in parts.items():chunks.setdefault(key,[]).append(value.cpu())
    payload={k:torch.cat(v) for k,v in chunks.items()}
    assert torch.isfinite(payload['x']).all() and torch.isfinite(payload['g']).all()
    torch.save(payload,HERE/(split+'.pt'))
    if split=='test':
        with np.load(HERE.parent/'all_counts/allocation/test_decisions.npz') as z:
            print('baseline archive',z.files,flush=True)
            ref=z['allocation'] if 'allocation' in z else z[z.files[0]]
            np.testing.assert_array_equal(ref.reshape(-1,3),payload['base'].numpy())
    print(split,len(payload['x']),payload['x'].shape,payload['g'].shape,flush=True)

def data(split):
    return {k:v.cuda() for k,v in load_pt(HERE/(split+'.pt')).items()}

if __name__=='__main__':prepare(sys.argv[1])

