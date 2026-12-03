"""Rebuild independent relative-pool SFT trajectories using the production account-specific expert."""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("PORTFOLIO_PROJECT", OUT.parents[1]))
P52 = PROJECT / "retail_sft_p52_20261201"
TEACHER = P52 / "gate_v2/multicomponent/account_open_v1"
sys.path.insert(0, str(TEACHER))
import build_expert as expert
from generate import SECTORS, STYLES, profile_pack, schedule, score
from paths import DATA

PANELS = {"train": DATA / "market/panel.npz", "pretrain": P52 / "gate_v2/prior/market/panel.npz"}
COUNTS = {"train": (10000, 5, 202612021), "pretrain": (2400, 2, 202612022)}
SECTOR_COUNTS = (2, 3, 5)


def eligible_days(panel, split):
    dates, symbols = panel["dates"], panel["symbols"]
    sectors = np.array([next(s for s, names in SECTORS.items() if sym in names) for sym in symbols])
    selector = [sectors == "金融", sectors == "信息技术", ~np.isin(sectors, ["金融", "信息技术"])]
    labels = schedule(dates)
    if split == "train":
        meta = list(csv.DictReader((DATA / "market/symbols.csv").open()))
        gids = np.array([int(row["global_tokenizer_index"]) for row in meta])
        lookup = np.load(P52 / "cache/lookup.npy", mmap_mode="r")
    valid = []
    for day in range(1, len(dates)-1):
        if split == "train" and (list(labels[day:day+2]) != ["sft_train"]*2 or labels[day-1].endswith("validation")):
            continue
        if not np.all(panel["lengths"][day-1:day+2] == 78):
            continue
        bars = panel["bars"][day-1:day+2]
        close = bars[...,3].reshape(-1,len(symbols))
        good = np.isfinite(bars).all((0,1,3)) & np.all(close>0,axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            good &= np.max(np.abs(np.diff(np.log(close),axis=0)),axis=0) < np.log(1.25)
        for key, d in [("fill",day),("delayed",day),("at_open",day+1)]:
            arr=panel[key][d]
            good &= np.all(np.isfinite(arr) & (arr>0),axis=0)
        if split == "train":
            t=day*78+np.maximum(-1,np.arange(78)-2)
            good &= (lookup[t[:,None],gids] >= 0).all(0)
        bins=[np.flatnonzero(good & mask) for mask in selector]
        if all(len(xs)>=n for xs,n in zip(bins,SECTOR_COUNTS)):
            valid.append((day,bins))
    return valid,sectors


def prepare(split, panel, folder):
    n, sharing, seed = COUNTS[split]
    rng=np.random.default_rng(seed)
    valid,sectors=eligible_days(panel,split)
    if not valid:
        raise ValueError("no eligible dates")
    count,fin,tech,freq,risk,annual,budget,review,style=profile_pack(n,rng)
    cash_nav=np.exp(rng.uniform(np.log(10000),np.log(500000),n))
    phase=rng.random(n)
    group=np.empty(n,int)
    initial=np.zeros((n,11))
    records=[None]*n
    days=[]; pools=[]
    date_order=np.resize(rng.permutation(len(valid)),n//sharing)
    rng.shuffle(date_order)
    all_used=set()
    freq_names=("none","one_to_three","four_plus","unreported")
    for g,ids in enumerate(np.array_split(rng.permutation(n),len(date_order))):
        d,bins=valid[date_order[g]]
        for attempt in range(500):
            pool=rng.permutation(np.concatenate([rng.choice(xs,k,replace=False) for xs,k in zip(bins,SECTOR_COUNTS)]))
            key=(d,tuple(sorted(pool)))
            if key not in all_used:break
        else:raise ValueError(("not enough distinct pools",d))
        all_used.add(key);days.append(d);pools.append(pool);group[ids]=g
        before=panel["bars"][d-1,-32:,:,3][:,pool].astype(float)
        finance=sectors[pool]=="金融";technology=sectors[pool]=="信息技术"
        for i in ids:
            ranks=score(before,style[i])+rng.gumbel(0,1.3,10)
            pos=[]
            for flag,mask in [(fin[i],finance),(tech[i],technology)]:
                if flag:
                    choices=np.flatnonzero(mask)
                    pos.append(choices[np.argmax(ranks[choices])])
            allowed=(~finance|fin[i]) & (~technology|tech[i])
            others=[j for j in np.argsort(-ranks) if allowed[j] and j not in pos]
            pos+=others[:count[i]-len(pos)]
            w=initial[i]
            if pos:
                exposure=rng.uniform(.45,.98)*(1 if risk[i]>0 else .7)
                v=(.4+rng.random(len(pos)))/np.std(np.diff(np.log(before[:,pos]),axis=0),axis=0).clip(.0005,None)**.35
                w[pos]=np.minimum(.495,exposure*v/v.sum())
            w[-1]=1-w.sum()
            assert (w[:10]>0).sum()==count[i]
            records[i]=dict(id=f"sft-v1-{split}-{i:05}",start=str(panel["dates"][d]),end=str(panel["dates"][d]),
                sessions=1,pool=panel["symbols"][pool].tolist(),initial_nav=cash_nav[i],initial_weights=w.tolist(),
                strategy=STYLES[style[i]],risk_tier=int(risk[i]),review_active=bool(review[i]),
                annual_frequency_bin=freq_names[freq[i]],annual_leg_budget=int(annual[i]),
                max_drawdown=float(budget[i]),frequency_phase=float(phase[i]))
    src=dict(day=np.array(days),pool=np.stack(pools),group=group,initial=initial)
    np.savez(folder/"layout.npz",**src)
    (folder/"accounts.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records))
    return src


def main(split, jobs):
    with np.load(PANELS[split]) as f:panel=dict(f)
    folder=OUT/split
    folder.mkdir(exist_ok=True)
    src=prepare(split,panel,folder)
    expert.source=src; expert.panel=panel; expert.folder=folder/"groups"
    expert.folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(jobs,mp_context=get_context("fork")) as ex:
        tasks=[ex.submit(expert.group,g) for g in range(len(src["day"]))]
        for n,task in enumerate(as_completed(tasks),1):
            task.result()
            if n%100==0:print(split,n,len(tasks),flush=True)
    print("expert done",split,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=COUNTS)
    parser.add_argument("--jobs",type=int,default=12)
    args=parser.parse_args()
    main(args.split,args.jobs)
