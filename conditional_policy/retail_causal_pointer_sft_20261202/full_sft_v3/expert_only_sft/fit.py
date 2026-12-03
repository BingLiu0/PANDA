"""Direct portfolio-code SFT using natural expert prefixes and actions in all splits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent.parent)]
from experiment import Tape, open_native, write, save
from evaluate import validate, test_eval, predict, _summarize
from model_v3 import build_model, START, START_SHA

BATCH, EPOCHS, SEED = 32, 12, 20261203
STEPS, WARMUP = 313, 188
BUDGET = STEPS * EPOCHS
PEAK = 1e-4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def terms_for(model, corpus, rows):
    market, weights, action, code, target = corpus.batch(rows)
    assets, context = model.sequence(market, weights, action, code, target)
    gate = F.binary_cross_entropy_with_logits(model.trigger(assets, context).float(), action.float())
    go = action.bool()
    if not go.any():
        return gate, None
    return gate, model.teacher_terms(assets[go], context[go], code[go], target[go])


def objective(arm, gate, field, n_points):
    if field is None:
        return gate
    count, order, shape = (field[k] for k in ("count","order","shape"))
    if arm in ("joint_token","joint_anchor"):
        return gate + (count + order + shape).sum()/n_points
    if arm == "natural_nll":
        return gate + (count + order + shape).mean()
    stages = field["stages"]
    active = stages > 0
    return (gate + count.mean() + (order/field["size"]).mean()
            + ((shape/stages.clamp_min(1)) * active).sum()/active.sum().clamp_min(1))


@torch.inference_mode()
def hard_eval(model, corpus):
    model.eval()
    points, trades = 0, 0
    totals = torch.zeros(4, dtype=torch.float64, device="cuda")
    for rows in torch.arange(len(corpus), device="cuda").split(BATCH):
        gate, field = terms_for(model, corpus, rows)
        n = len(rows)*corpus.a.shape[1]
        totals[0] += gate.double()*n
        points += n
        if field is None:
            continue
        trades += len(field["count"])
        for j,k in enumerate(("count","order","shape"),1):
            totals[j] += field[k].sum()
    assert points == corpus.a.numel() and trades == corpus.a.sum().item() and trades > 0
    vals = totals.tolist()
    parts = dict(gate=vals[0]/points, **{k: v/trades for k,v in zip(("count","order","shape"),vals[1:])})
    return dict(nll=sum(parts.values()), **parts, points=points, trades=trades)


def epoch_metrics(model, corpora):
    losses = {k: hard_eval(model,c) for k,c in corpora.items()}
    val = validate(model,corpora["validation"])
    return dict(train_nll=losses["train"]["nll"],val_nll=losses["validation"]["nll"],
                test_nll=losses["test"]["nll"], losses=losses, threshold=val["threshold"],
                confirm_hits=val["confirmation"]["hits"], confirm_trades=val["confirmation"]["expert"])


def lr_at(step):
    if step <= WARMUP:
        return PEAK*step/WARMUP
    decay = .5*(1+math.cos(math.pi*(step-WARMUP)/(BUDGET-WARMUP)))
    return PEAK*(.1+.9*decay)


def initialize():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model = build_model(warm_start=True).cuda()
    tape = Tape()
    corpora = {name: open_native(name,tape) for name in ("train","validation","test")}
    assert [len(c) for c in corpora.values()] == [10000,2000,2000]
    return model, corpora


def train(arm, folder):
    if (folder/"done.json").is_file():
        return
    m, corpora = initialize()
    train_data = corpora["train"]
    pars = [p for p in m.parameters() if p.requires_grad]
    anchor = [p.detach().clone() for p in pars] if arm == "joint_anchor" else []
    opt = torch.optim.AdamW(pars,lr=PEAK,betas=(.9,.98),weight_decay=.05)
    config = dict(arm=arm,model=type(m).__name__,epochs=EPOCHS,steps_per_epoch=STEPS,total_updates=BUDGET,
                  early_stopping=False,batch=BATCH,trajectories_per_epoch=len(train_data),last_batch=16,
                  warmup=WARMUP,peak_lr=PEAK,lr_floor=PEAK*.1,betas=[.9,.98],weight_decay=.05,clip_norm=1.,
                  seed=SEED,trainable=sum(p.numel() for p in pars),source="natural expert",start=str(START),start_sha256=START_SHA)
    if arm.startswith("joint_"):
        config.update(average="one joint action-portfolio NLL per decision point",
                      anchor_lambda=.25 if arm=="joint_anchor" else 0., anchor_parameters=sum(p.numel() for p in anchor))
    write(folder/"config.json",config)
    path = folder/"resume.pt"
    hist = []
    if path.exists():
        snap=torch.load(path,weights_only=False,map_location="cpu")
        if snap["config"] != config:
            raise ValueError("resume config changed")
        m.load_state_dict(snap["model"]); opt.load_state_dict(snap["optimizer"]); hist=snap["history"]
    if not hist:
        write(folder/"progress.json",dict(stage="initial_evaluation",epoch=0,updates=0,total=BUDGET))
        hist.append(dict(epoch=0,objective=None,**epoch_metrics(m,corpora)))
        write(folder/"epochs.json",hist)
    for epoch in range(hist[-1]["epoch"]+1,EPOCHS+1):
        m.train()
        torch.manual_seed(SEED+epoch); torch.cuda.manual_seed_all(SEED+epoch)
        permutation=np.random.default_rng(SEED+epoch).permutation(len(train_data))
        rows=torch.as_tensor(permutation,device="cuda").split(BATCH)
        assert len(rows)==STEPS and len(rows[-1])==16
        accumulated=0.; supervised_total=0.; anchor_total=0.; tick=time.monotonic()
        for idx,ix in enumerate(rows,1):
            begin=time.monotonic()
            updates=(epoch-1)*STEPS+idx
            rate=lr_at(updates)
            for group in opt.param_groups: group["lr"]=rate
            opt.zero_grad(set_to_none=True)
            supervised=objective(arm,*terms_for(m,train_data,ix),len(ix)*train_data.a.shape[1])
            penalty=(.125*sum((p-ref).square().sum() for p,ref in zip(pars,anchor))
                     if anchor else supervised.new_zeros(()))
            loss=supervised+penalty
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
            opt.step()
            value=float(loss.detach()); accumulated+=value
            if arm.startswith("joint_"):
                pen=float(penalty.detach()); anchor_total+=pen; supervised_total+=(value-pen)
            if idx==1 or idx%20==0 or idx==STEPS:
                write(folder/"progress.json",dict(stage="train",epoch=epoch,step=idx,steps=STEPS,
                      updates=updates,total=BUDGET,seconds_per_step=time.monotonic()-begin,
                      mean_step=(time.monotonic()-tick)/idx,batch_loss=value,lr=rate,grad_norm=float(grad)))
        seconds=time.monotonic()-tick
        write(folder/"progress.json",dict(stage="evaluate",epoch=epoch,step=idx,steps=STEPS,updates=updates,total=BUDGET))
        row=dict(epoch=epoch,updates=updates,objective=accumulated/STEPS,training_seconds=seconds,samples=[len(train_data)],
                 **epoch_metrics(m,corpora))
        if arm.startswith("joint_"):
            row.update(supervised_objective=supervised_total/STEPS,anchor_penalty=anchor_total/STEPS)
        hist.append(row)
        save(folder/f"epoch_{epoch:02}.pt",dict(epoch=epoch,arm=arm,model=m.state_dict(),threshold=row["threshold"]))
        save(path,dict(config=config,model=m.state_dict(),optimizer=opt.state_dict(),history=hist))
        write(folder/"epochs.json",hist)
        print(f"epoch {epoch:2d}/{EPOCHS} objective {row['objective']:.6f} train {row['train_nll']:.6f} val {row['val_nll']:.6f} test {row['test_nll']:.6f} confirm {row['confirm_hits']}/{row['confirm_trades']}",flush=True)
    best=max(hist[1:],key=lambda h:(h["confirm_hits"]/h["confirm_trades"],-h["val_nll"],-h["epoch"]))
    src=folder/f"epoch_{best['epoch']:02}.pt"
    dest=folder/"best.pt"
    if dest.exists(): dest.unlink()
    os.link(src,dest)
    write(folder/"done.json",dict(epochs=EPOCHS,updates=BUDGET,best_epoch=best["epoch"],threshold=best["threshold"],
                                 confirm_hits=best["confirm_hits"],confirm_trades=best["confirm_trades"],sha256=digest(src)))


@torch.inference_mode()
def natural_generation(folder):
    m, corpora = initialize()
    done = json.loads((folder/"done.json").read_text())
    assert digest(folder/"best.pt")==done["sha256"]
    train_data=corpora["train"]
    train_stats={}
    for epoch in sorted({0,done["best_epoch"],EPOCHS}):
        snap=torch.load(folder/f"epoch_{epoch:02}.pt" if epoch else START,weights_only=True,map_location="cpu")
        if epoch:
            m.load_state_dict(snap["model"])
        threshold=snap["threshold"]
        scores,code,_=predict(m,train_data)
        train_stats[epoch]=dict(threshold=threshold,**_summarize(train_data.a.cpu().numpy().astype(bool),
                                     train_data.y.cpu().numpy(),scores>=threshold,code))
        write(folder/f"test_{epoch:02}.json",dict(epoch=epoch,threshold=threshold,natural=test_eval(m,corpora["test"],threshold)))
    write(folder/"train_generation.json",train_stats)
    write(folder/"progress.json",dict(stage="completed",epoch=EPOCHS,updates=BUDGET,total=BUDGET))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=("natural_nll","field_balanced","joint_token","joint_anchor"))
    args=cli.parse_args()
    folder=ROOT/"runs"/args.arm
    folder.mkdir(parents=True,exist_ok=True)
    train(args.arm,folder)
    natural_generation(folder)
