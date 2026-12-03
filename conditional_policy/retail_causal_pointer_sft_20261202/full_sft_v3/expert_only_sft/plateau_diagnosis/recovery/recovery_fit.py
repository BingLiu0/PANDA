"""Fixed-budget expert-only SFT, validation tracked with unmodified inference inputs."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
import fit
from evaluate import validate, test_eval
from model_v3 import SeparatePortfolioHeads
from experiment import Tape, open_native, write, save

SEED=fit.SEED
PEAK=1.5e-5
WARMUP=40
STEPS=313
EPOCHS=12
BUDGET=STEPS*EPOCHS

class UnfrozenPortfolio(SeparatePortfolioHeads):
    def train(self,mode=True):
        return torch.nn.Module.train(self,mode)

def setup():
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")

def create():
    model=UnfrozenPortfolio()
    ck=torch.load(ROOT/"pretrain_only.pt",map_location="cpu",weights_only=True)
    status=model.load_state_dict(ck["model"],strict=False)
    adapters={name for name,p in model.named_parameters() if "_adapter." in name}
    assert set(status.missing_keys)==adapters and not status.unexpected_keys
    model.requires_grad_(True)
    for mod in model.modules():
        if isinstance(mod,torch.nn.Dropout):mod.p=.15
        if isinstance(mod,torch.nn.MultiheadAttention):mod.dropout=.15
    return model.cuda()

def rate(step):
    if step<=WARMUP:return PEAK*step/WARMUP
    return PEAK*(.05+.95*.5*(1+math.cos(math.pi*(step-WARMUP)/(BUDGET-WARMUP))))

def nll(m,data):
    d=fit.hard_eval(m,data)
    d["joint"]=d["gate"]+d["trades"]/d["points"]*(d["count"]+d["order"]+d["shape"])
    return d

def metrics(m,corpora):
    values={s:nll(m,c) for s,c in corpora.items()}
    v=validate(m,corpora["validation"])
    return dict(losses=values,train_nll=values["train"]["nll"],val_nll=values["validation"]["nll"],
                train_joint=values["train"]["joint"],val_joint=values["validation"]["joint"],
                threshold=v["threshold"],confirm_hits=v["confirmation"]["hits"],confirm_trades=v["confirmation"]["expert"],
                confirmation=v["confirmation"],confirmation_by_day=v["confirmation_by_day"])

def step_loss(m,batch,augment):
    market,w,a,y,p=batch
    if augment is not None:
        market=augment(market)
    assets,ctx=m.sequence(market,w,a,y,p)
    g=F.binary_cross_entropy_with_logits(m.trigger(assets,ctx),a.float())
    mask=a.bool()
    if not mask.any():return g
    terms=m.teacher_terms(assets[mask],ctx[mask],y[mask],p[mask])
    return fit.objective("joint_token",g,terms,a.numel())

def train(arm):
    folder=ROOT/"runs"/arm
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"done.json").exists():return
    setup()
    if arm=="F":
        from kronos_fusion import create_fused, open_fused
        factory,reader=create_fused,open_fused
    else:
        factory,reader=create,open_native
    m=factory()
    tape=Tape()
    corpora={s:reader(s,tape) for s in ["train","validation"]}
    train_data=corpora["train"]
    augment=None
    if arm=="B":
        from b_augmentation import augment_batch
        augment=augment_batch
    parameters=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=PEAK,betas=(.9,.98),weight_decay=.05)
    cfg=dict(arm=arm,init_source="earlier expert pretraining only",start_sha=fit.digest(ROOT/"pretrain_only.pt"),
             seed=SEED,trainable=sum(p.numel() for p in parameters),epochs=EPOCHS,updates=BUDGET,
             steps_per_epoch=STEPS,peak=PEAK,lr_floor=.05*PEAK,warmup=WARMUP,dropout=.15,
             loss="joint per decision",early_stop=False,batch=32,betas=[.9,.98],weight_decay=.05,
             clip=1.,training_augmentation="Kronos feature block mask" if augment else None)
    if arm=="F":
        cfg["kronos_fusion"]=dict(source_dimension=1664,bottleneck=32,output=48,
            added_parameters=sum(p.numel() for p in m.kronos_residual.parameters()),
            final_projection_zero_initialized=True,original_projected_features=True,causal_native_cache_keys=True)
    write(folder/"config.json",cfg)
    resume=folder/"resume.pt"
    if resume.exists():
        ck=torch.load(resume,map_location="cpu",weights_only=False);assert ck["config"]==cfg
        hist=ck["history"];m.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
    else:
        hist=[dict(epoch=0,updates=0,objective=None,**metrics(m,corpora))]
        write(folder/"epochs.json",hist)
    for ep in range(hist[-1]["epoch"]+1,EPOCHS+1):
        torch.manual_seed(SEED+ep);torch.cuda.manual_seed_all(SEED+ep)
        indices=torch.as_tensor(np.random.default_rng(SEED+ep).permutation(len(train_data)),device="cuda")
        chunks=indices.split(32);assert len(chunks)==STEPS
        m.train()
        assert all(x.training for x in m.modules())
        t=time.monotonic();sumloss=0.
        for s,ix in enumerate(chunks,1):
            tick=time.monotonic()
            u=(ep-1)*STEPS+s
            for group in opt.param_groups:group["lr"]=rate(u)
            opt.zero_grad(set_to_none=True)
            loss=step_loss(m,train_data.batch(ix),augment)
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            opt.step()
            value=float(loss.detach());sumloss+=len(ix)*value
            if s==1 or s%20==0 or s==STEPS:
                write(folder/"progress.json",dict(stage="train",epoch=ep,step=s,steps=STEPS,updates=u,total=BUDGET,
                      seconds_per_step=time.monotonic()-tick,lr=rate(u),batch_loss=value,grad_norm=float(gn)))
        write(folder/"progress.json",dict(stage="evaluate",epoch=ep,updates=u,total=BUDGET))
        seconds=time.monotonic()-t
        row=dict(epoch=ep,updates=u,objective=sumloss/len(train_data),training_seconds=seconds,
                 **metrics(m,corpora))
        hist.append(row)
        save(folder/f"epoch_{ep:02}.pt",dict(model=m.state_dict(),epoch=ep,threshold=row["threshold"]))
        save(resume,dict(config=cfg,history=hist,optimizer=opt.state_dict(),model=m.state_dict()))
        write(folder/"epochs.json",hist)
        print(ep,row["train_joint"],row["val_joint"],row["confirm_hits"],flush=True)
    best=min(hist[1:],key=lambda x:x["val_joint"])
    strict=max(hist[1:],key=lambda x:(x["confirm_hits"],-x["val_joint"]))
    write(folder/"done.json",dict(epoch=EPOCHS,updates=BUDGET,min_val_loss_epoch=best["epoch"],
                                  max_val_strict_epoch=strict["epoch"],test_opened=False))
    write(folder/"progress.json",dict(stage="completed",epoch=EPOCHS,updates=BUDGET,total=BUDGET))

def evaluate_locked(arm,epoch):
    folder=ROOT/"runs"/arm
    lock=json.loads((ROOT/("test_lock_fusion.json" if arm=="F" else "test_lock.json")).read_text())
    assert epoch in lock["epochs"][arm]
    path=folder/f"epoch_{epoch:02}.pt"
    assert fit.digest(path)==lock["sha256"][arm][str(epoch)]
    setup()
    if arm=="F":
        from kronos_fusion import create_fused,open_fused
        m=create_fused();reader=open_fused
    else:
        m=create();reader=open_native
    ck=torch.load(path,map_location="cpu",weights_only=True)
    m.load_state_dict(ck["model"]);m.eval()
    data=reader("test",Tape())
    out=test_eval(m,data,ck["threshold"])
    write(folder/f"test_{epoch:02}.json",dict(epoch=epoch,threshold=ck["threshold"],natural=out,loss=nll(m,data)))

if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("arm",choices=("A","B","F"));cli.add_argument("--test-epoch",type=int)
    args=cli.parse_args()
    if args.test_epoch is None:train(args.arm)
    else:evaluate_locked(args.arm,args.test_epoch)
