"""Matched experiments for direct autoregressive Portfolio codes on the December 2 data."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get("PORTFOLIO_PROJECT",HERE.parent))
DATA=PROJECT/"retail_sim_sft_rl_20261130/sft_market_diversity_v1"
OLD=PROJECT/"retail_sft_p52_20261201/gate_v2/multicomponent/account_open_v1/ar_generator"
sys.path.insert(0,str(DATA))
from reader import open_native
from build import TEACHER
sys.path.insert(0,str(OLD))
from data import Tape
from portfolio_ar_net import build
sys.path.insert(0,str(HERE))

ARMS=("legacy","pointer_hard","pointer_aux")
SEED=20261202
BATCH=32

def write(path,data):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)

def save(path,data):
    tmp=path.with_suffix(".partial")
    torch.save(data,tmp)
    os.replace(tmp,path)

def create(arm):
    if arm=="legacy":return build("native_copy").cuda()
    from model import CausalAssetPointer
    return CausalAssetPointer().cuda()

def batch_loss(arm,model,batch,weights):
    if arm=="legacy":return model.loss(*batch)
    from objective import loss
    return loss(model,batch,trade_weights=weights,recipe="improved" if arm=="pointer_aux" else "hard")

def set_rate(opt,peak,step,nsteps,warm):
    warm=max(1,min(warm,nsteps))
    if step<=warm:mult=step/warm
    else:mult=.30+.70*(1+math.cos(math.pi*(step-warm)/max(1,nsteps-warm)))/2
    for pg in opt.param_groups:pg["lr"]=peak*mult

def optimize_epoch(model,corpus,opt,arm,epoch,stage,peak,total_epochs,folder):
    model.train()
    start=time.monotonic();total=0.;items=0
    rng=torch.Generator(device="cuda").manual_seed(SEED+epoch+1000*(stage=="formal"))
    batches=torch.randperm(len(corpus),device="cuda",generator=rng).split(BATCH)
    for step,ix in enumerate(batches,1):
        tick=time.monotonic()
        set_rate(opt,peak,(epoch-1)*len(batches)+step,total_epochs*len(batches),min(100,len(batches)))
        opt.zero_grad(set_to_none=True)
        loss=batch_loss(arm,model,corpus.batch(ix),corpus.trade_code_weight[ix])
        if not torch.isfinite(loss):raise FloatingPointError((stage,epoch,step))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        val=float(loss.detach());total+=val*len(ix);items+=len(ix)
        if step==1 or step%20==0 or step==len(batches):
            write(folder/"progress.json",dict(stage=stage,epoch=epoch,max_epochs=total_epochs,batch=step,batches=len(batches),
                batch_loss=val,seconds_per_step=time.monotonic()-tick,mean_step=(time.monotonic()-start)/step,lr=opt.param_groups[0]["lr"],grad_norm=float(grad),
                peak_gib=torch.cuda.max_memory_allocated()/1024**3))
    return dict(objective=total/items,seconds=time.monotonic()-start)

@torch.inference_mode()
def hard_nll(model,corpus,ids=None):
    model.eval()
    points=0;trades=0;gate=0.;fields=0.
    if ids is None:ids=torch.arange(len(corpus),device="cuda")
    for ix in ids.split(BATCH):
        batch=corpus.batch(ix);e,c=model.sequence(*batch);a,y,p=batch[2:];active=a.bool()
        gate+=float(F.binary_cross_entropy_with_logits(model.trigger(e,c),a.float(),reduction="sum"))
        points+=a.numel();n=int(active.sum());trades+=n
        if n:
            ref=model.anchor_history(y)[active] if model.edit else None
            fields+=n*float(model.decode(e[active],c[active],y[active],p[active],ref))
    return dict(nll=gate/points+fields/max(1,trades),gate_bce=gate/points,trade_code_nll=fields/max(1,trades),points=points,trades=trades)

def train(arm):
    path=HERE/"runs"/arm
    path.mkdir(parents=True,exist_ok=True)
    if (path/"done.json").exists():
        print("already completed",arm,flush=True);return
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model=create(arm)
    config=dict(seed=SEED,batch=BATCH,initialization="scratch",pretrain_epochs=3,formal_max_epochs=20,early_stop_patience=4,
        pretrain_lr=3e-4,formal_lr=2e-4,weight_decay=.03,clip_norm=1.,pretrain_accounts=2400,formal_accounts=10000,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),recipe=arm)
    write(path/"config.json",config)
    last=path/"resume.pt"
    state=torch.load(last,weights_only=False,map_location="cpu") if last.exists() else None
    tape=None;va=None
    history=[] if state is None else state["history"]
    for stage,split,max_ep,lr in [("pretraining","pretrain",3,.0003),("formal","train",20,.0002)]:
        if state is not None and state["stage"]=="formal" and stage=="pretraining":continue
        if stage=="formal":
            tape=Tape()
            va=open_native("validation",tape)
        corpus=open_native(split,tape)
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.03,betas=(.9,.98))
        first=1;best=(-1.,-1.,float("-inf"));stale=0
        if state is not None and state["stage"]==stage:
            model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
            torch.random.set_rng_state(state["rng"]);torch.cuda.set_rng_state(state["cuda_rng"])
            first=state["epoch"]+1;best=state["best"];stale=state["stale"]
        for ep in range(first,max_ep+1):
            if stage=="formal" and stale>=4:break
            row=optimize_epoch(model,corpus,opt,arm,ep,stage,lr,max_ep,path)
            row.update(stage=stage,epoch=ep)
            if stage=="formal":
                from evaluate import validate
                row["validation_loss"]=hard_nll(model,va)
                # Same fixed 512-account natural-training diagnostic panel for both architectures and losses.
                ids=torch.from_numpy(np.sort(np.random.default_rng(610).choice(len(corpus),512,replace=False))).cuda()
                row["training_loss"]=hard_nll(model,corpus,ids)
                val=validate(model,va,batch_size=BATCH)
                write(path/f"validation_{ep:02}.json",val)
                conf=val["confirmation"]
                row.update(confirmation=conf,threshold=val["threshold"])
                # Original acceptance metric is the primary endpoint; hard conditional likelihood breaks exact-count ties.
                score=(conf["strict"],-row["validation_loss"]["nll"],0.)
                ck=dict(model=model.state_dict(),threshold=val["threshold"],epoch=ep,arm=arm)
                save(path/f"epoch_{ep:02}.pt",ck)
                if score>best:
                    best=score;stale=0;save(path/"best.pt",ck)
                else:stale+=1
            history.append(row);write(path/"epochs.json",history)
            save(last,dict(stage=stage,epoch=ep,best=best,stale=stale,model=model.state_dict(),
                          optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),history=history))
            print(stage,ep,row["objective"],row.get("validation_loss"),None if stage=="pretraining" else conf["strict"],flush=True)
        del corpus,opt
        torch.cuda.empty_cache()
    ck=torch.load(path/"best.pt",weights_only=True,map_location="cpu")
    write(path/"done.json",dict(best_epoch=ck["epoch"],threshold=ck["threshold"],epochs=history[-1]["epoch"],selection="validation confirmation expert TRADE strict accuracy, then full-validation hard loss"))
    write(path/"progress.json",dict(stage="training_complete",epoch=history[-1]["epoch"]))

def final(arm):
    from evaluate import test_eval
    from rollout import simulate
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    folder=HERE/"runs"/arm
    if not (folder/"done.json").is_file():raise ValueError("training incomplete")
    selection_file=HERE/"runs"/"locked_selection.json"
    if not selection_file.is_file():
        raise ValueError("Run lock_selection.py after training all three arms and before testing")
    selected=json.loads(selection_file.read_text())["arms"][arm]
    ck=torch.load(folder/"best.pt",weights_only=True)
    if (ck["arm"],ck["epoch"],ck["threshold"])!=(arm,selected["epoch"],selected["threshold"]):
        raise ValueError("Checkpoint no longer matches the locked validation selection")
    tape=Tape();test=open_native("test",tape);model=create(arm)
    model.load_state_dict(ck["model"]);model.eval()
    report=test_eval(model,test,ck["threshold"],batch_size=BATCH)
    report["hard_loss"]=hard_nll(model,test);report["epoch"]=ck["epoch"];write(folder/"test.json",report)
    if not (folder/"closed_loop.json").is_file():
        group=test.groups;out=simulate(model,ck["threshold"],test.market,test.initial,test.days[group],test.pools[group],tape.panel,group,block=128)
        write(folder/"closed_loop.json",dict(accounts=len(test),decisions=out["action"].size,
             signals=int(out["action"].sum()),fills=int(out["fills"].sum()),mean_net=float(out["net"].mean()),mean_hold=float(out["hold"].mean()),
             mean_mdd=float(out["mdd"].mean()),mean_fee=float(out["cost"].mean()),excess=float(np.mean(out["net"]-out["hold"]))))
    retrospective=[]
    for f in sorted(folder.glob("epoch_*.pt")):
        ck=torch.load(f,weights_only=True);model.load_state_dict(ck["model"])
        retrospective.append(dict(epoch=ck["epoch"],**hard_nll(model,test)))
    write(folder/"test_losses_after_lock.json",retrospective)
    write(folder/"progress.json",dict(stage="completed",epochs=len(retrospective)))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("--test",action="store_true")
    args=parser.parse_args()
    (final if args.test else train)(args.arm)
