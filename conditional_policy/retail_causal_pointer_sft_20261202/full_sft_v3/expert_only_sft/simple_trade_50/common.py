"""Isolated simple-trade experiments over the existing teacher-forced reader."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
FRONT=ROOT.parent/"front_structure_v3"
sys.path.insert(0,str(FRONT))
from policy import load_policy,fit
from evaluate import validation_dates
import torch
from torch.nn import functional as F
import numpy as np
import json

def read(p):
    return json.loads(p.read_text())

def capture(front,batch):
    market,w,a,y,p=batch
    e,c,x,b=front.inputs(batch)
    z=front.logits(x,b)
    n=c.shape[1]
    past=c[...,front.native.width+18:].reshape(*w.shape[:2],6,20)
    # The base policy shifted the portfolio before producing this payload.
    order=past[...,:11].long()
    age=past[...,19].clamp(1,65)
    valid=age<=64
    desc=w.argsort(-1,descending=True)
    n_held=(w>1.e-8).sum(-1)
    mkt=F.pad(market[...,:11],(0,0,0,1))
    rank=(1+desc.argsort(-1)).float()/11
    hist_rank=(F.one_hot((order-1).clamp(0,10),11)*((order>0)[...,None])).float()
    # For each past TRADE, distinguish the first two positions and membership.
    hfeat=torch.stack([hist_rank[...,0,:],hist_rank[...,1,:],hist_rank.sum(-2)],-1)
    hfeat=(hfeat*valid[...,None,None]).transpose(-3,-2).flatten(-2)
    local=torch.cat([w[...,None],rank[...,None],(w>1.e-8)[...,None],mkt,
                     (mkt-mkt[...,:10,:].mean(-2,keepdim=True)),hfeat],-1)
    # Small per-asset table; the frozen pointer decoder exposes a per-asset support score.
    raw=c[...,:front.native.width]
    co=raw+front.native.code_context_adapter(raw);ea=e+front.native.code_asset_adapter(e)
    mem,alloc=front.native.auxiliary_logits(ea,co)
    local=torch.cat([local,mem[...,None].clamp(-15,15),alloc[...,None].clamp(-15,15)],-1)
    target_order,count,byte=front.native.fields(y)
    assert front.native.stages[1].item()==0 and front.native.stages[2].item()==1
    return dict(glob=torch.cat([x,z.clamp(-12,12)],-1),asset=local,
                past_order=order[...,:2].clamp(0,11).byte(),past_count=(order>0).sum(-1).byte(),
                past_byte=past[...,11].clamp(0,255).byte(),age=age.byte(),action=a.byte(),
                count=count.byte(),order=target_order[...,:2].byte(),byte=byte[...,0].byte(),native=z)

@torch.no_grad()
def make(split):
    m,_=load_policy(FRONT/"joint")
    m.eval()
    d=fit.open_native(split,None if split=="pretrain" else fit.Tape())
    parts={}
    for ix in torch.arange(len(d),device='cuda').split(24):
        vals=capture(m,d.batch(ix))
        for k,v in vals.items():
            if not torch.isfinite(v).all():raise ValueError(k)
            parts.setdefault(k,[]).append(v.cpu())
    data={k:torch.cat(v) for k,v in parts.items()}
    data["days"]=torch.tensor(d.account_days)
    for k in ("glob","asset"):
        data[k]=data[k].half()
    fit.save(ROOT/f"{split}.cache.pt",data)
    print(split,{k:list(v.shape) for k,v in data.items()},flush=True)

if __name__=="__main__":
    for split in sys.argv[1:]:make(split)
