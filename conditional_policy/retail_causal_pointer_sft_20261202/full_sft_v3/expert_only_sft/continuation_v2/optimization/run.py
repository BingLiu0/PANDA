"""Matched fixed-budget SFT on formal expert prefixes with optional historical experts."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plateau_diagnosis/recovery"))
import recovery_fit as base

CONFIGS = {
    "S": {"peak": 4.5e-5, "earlier_accounts": 0},
    "T": {"peak": 4.5e-5, "earlier_accounts": 8},
    "U": {"peak": 1e-5, "earlier_accounts": 0},
    "V": {"peak": 1e-5, "earlier_accounts": 32},
    "W": {"peak": 1e-5, "earlier_accounts": 8},
    "X": {"peak": 2e-5, "earlier_accounts": 8, "history_lr": .002},
}
EPOCHS = 12
UPDATES = 313
WARM = 40
SEED = base.SEED


def starting_file(arm):
    return base.fit.START if arm in ("U","V","W","X") else base.ROOT/"pretrain_only.pt"


def create_model(arm):
    if arm == "X":
        sys.path.insert(0,str(HERE.parent/"shape"))
        from fit_shape import model as make_history_model
        m=make_history_model("guard")
        for name in ("byte_output","byte_embed","shape_cell","residual_embed","order_hidden","gap","shape_step","byte_prior","geometry"):
            getattr(m,name).requires_grad_(True)
        return m
    model=base.create()
    if arm in ("U","V","W","X"):
        saved=torch.load(starting_file(arm),map_location="cpu",weights_only=True)["model"]
        status=model.load_state_dict(saved,strict=False)
        expected={name for name,_ in model.named_parameters() if "_adapter." in name}
        assert set(status.missing_keys)==expected and not status.unexpected_keys
    return model


def get_data(arm, split, tape):
    data = base.open_native(split, tape)
    if arm in ("S","T"):
        data.market[..., 11:] = 0
    return data


def lr_at(step, peak):
    if step <= WARM:
        return peak * step / WARM
    fraction = (step - WARM) / (EPOCHS * UPDATES - WARM)
    return peak * (.05 + .95 * .5 * (1 + math.cos(math.pi * fraction)))


def pool_days(rows, days):
    return [[int(i) for i in rows[days[rows] == day]] for day in np.unique(days[rows])]


def train(arm):
    base.setup()
    cfg = CONFIGS[arm]
    path = HERE / arm
    path.mkdir(exist_ok=True)
    if (path / "locked.json").exists():
        return
    tape = base.Tape()
    corpora = {name:get_data(arm, name, tape) for name in ("train", "validation")}
    train_data = corpora["train"]
    earlier = get_data(arm, "pretrain", None) if cfg["earlier_accounts"] else None
    earlier_by_day = pool_days(np.arange(len(earlier)), earlier.account_days) if earlier else []
    model = create_model(arm)
    params=[p for p in model.parameters() if p.requires_grad]
    groups=[{"params":params,"peak":cfg["peak"]}]
    if arm=="X":
        copy_ids={id(p) for p in model.expert_score.parameters()} | {id(model.mix_gate)}
        groups=[{"params":[p for p in params if id(p) in copy_ids],"peak":cfg["history_lr"]},
                {"params":[p for p in params if id(p) not in copy_ids],"peak":cfg["peak"]}]
    optimizer = torch.optim.AdamW(groups, lr=cfg["peak"], betas=(.9,.98), weight_decay=.05)
    config = dict(**cfg, batch=32, updates_per_epoch=UPDATES, epochs=EPOCHS, seed=SEED, input=("raw11 plus account and expert histories" if arm in ("S","T") else "raw11 and fixed Kronos plus account and expert histories"), dropout=.15, warmup=WARM, lr_floor=.05*cfg["peak"], grad_clip=1., early_stop=False, earlier_unique_dates=len(earlier_by_day), init_sha256=base.fit.digest(starting_file(arm)))
    snap = path/"resume.pt"
    if snap.exists():
        saved = torch.load(snap,map_location="cpu",weights_only=False)
        assert saved["config"] == config
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        hist,early = saved["history"],saved["early"]
    else:
        base.write(path/"config.json",config)
        hist = [dict(epoch=0,updates=0, **base.metrics(model,corpora))]
        early = []
        base.write(path/"epochs.json",hist)
    # Reporting panel is date-stratified. It is never used by the optimizer or selection.
    prng = np.random.default_rng(7231)
    panel = np.concatenate([prng.choice(rows, min(4,len(rows)), replace=False) for rows in pool_days(np.arange(len(train_data)),train_data.account_days)])
    def probe(step):
        model.eval()
        with torch.no_grad():
            loss = sum(len(ix) * float(base.step_loss(model,train_data.batch(ix),None)) for ix in torch.as_tensor(panel,device="cuda").split(32))/len(panel)
        early.append(dict(step=step,joint=loss,accounts=len(panel),dates=len(np.unique(train_data.account_days[panel]))))
        base.write(path/"first_epoch_probe.json",early)
        model.train()
    if not early:
        probe(0)
    for ep in range(hist[-1]["epoch"]+1,EPOCHS+1):
        model.train()
        torch.manual_seed(SEED+ep)
        torch.cuda.manual_seed_all(SEED+ep)
        rng = np.random.default_rng(SEED+ep)
        order = torch.as_tensor(rng.permutation(len(train_data)),device="cuda")
        extra_rng = np.random.default_rng(SEED+30000+ep)
        total=0.
        sec=time.monotonic()
        for step,ids in enumerate(order.split(32),1):
            at=(ep-1)*UPDATES+step
            tick=time.monotonic()
            rate=lr_at(at,cfg["peak"])
            for group in optimizer.param_groups:
                group["lr"]=lr_at(at,group.get("peak",cfg["peak"]))
            batch=train_data.batch(ids)
            if earlier is not None:
                n_early=max(1,len(ids)*cfg["earlier_accounts"]//32)
                chosen_days=extra_rng.choice(len(earlier_by_day),size=n_early,replace=False)
                extra_ids=[extra_rng.choice(earlier_by_day[d]) for d in chosen_days]
                other=earlier.batch(torch.as_tensor(extra_ids,device="cuda"))
                batch=tuple(torch.cat((current,past),dim=0) for current,past in zip(batch,other))
            optimizer.zero_grad(set_to_none=True)
            loss=base.step_loss(model,batch,None)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            total+=float(loss.detach())*len(ids)
            if step==1 or step%20==0 or step==UPDATES:
                base.write(path/"progress.json",dict(stage="train",epoch=ep,step=step,steps=UPDATES,updates=at,total=EPOCHS*UPDATES,lr=rate,seconds_per_step=time.monotonic()-tick,batch_loss=float(loss.detach()),gradient_norm=float(norm)))
            if ep==1 and step in (1,5,20,40,80,160,313):
                probe(step)
        base.write(path/"progress.json",dict(stage="evaluate",updates=at,epoch=ep,total=EPOCHS*UPDATES))
        row=dict(epoch=ep,updates=at,objective=total/len(train_data),training_seconds=time.monotonic()-sec,**base.metrics(model,corpora))
        hist.append(row)
        base.save(path/f"epoch_{ep:02}.pt",dict(model=model.state_dict(),threshold=row["threshold"]))
        base.save(snap,dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),history=hist,early=early))
        base.write(path/"epochs.json",hist)
        print(arm,ep,row["train_joint"],row["val_joint"],row["confirm_hits"],flush=True)
    by_loss=min(hist,key=lambda r:r["val_joint"])["epoch"]
    by_strict=max(hist,key=lambda r:(r["confirm_hits"],-r["val_joint"]))["epoch"]
    epochs=sorted(set((0,by_loss,by_strict,EPOCHS)))
    base.write(path/"locked.json",dict(loss=by_loss,strict=by_strict,final=EPOCHS,sha256={str(e):base.fit.digest(path/f"epoch_{e:02}.pt" if e else starting_file(arm)) for e in epochs}))
    base.write(path/"progress.json",dict(stage="completed",updates=UPDATES*EPOCHS,total=UPDATES*EPOCHS,epoch=EPOCHS))

def test(arm):
    path=HERE/arm
    locks=json.loads((path/"locked.json").read_text())
    base.setup()
    data=get_data(arm,"test",base.Tape())
    model=create_model(arm)
    hist=json.loads((path/"epochs.json").read_text())
    curve=[]
    for row in hist:
        ep=row["epoch"]
        f=path/f"epoch_{ep:02}.pt" if ep else starting_file(arm)
        if str(ep) in locks["sha256"]:
            assert base.fit.digest(f)==locks["sha256"][str(ep)]
        if ep:
            model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["model"])
        loss=base.nll(model,data)
        curve.append(dict(epoch=ep,test_joint=loss["joint"]))
        if str(ep) in locks["sha256"]:
            base.write(path/f"test_{ep:02}.json",dict(epoch=ep,loss=loss,natural=base.test_eval(model,data,row["threshold"])))
    base.write(path/"retrospective_test_loss.json",curve)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=CONFIGS)
    cli.add_argument("--test",action="store_true")
    args=cli.parse_args()
    (test if args.test else train)(args.arm)
