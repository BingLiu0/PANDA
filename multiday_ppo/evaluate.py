"""Chronological 2025 selection and independent 2026 short-horizon evaluation."""

import argparse
import json
import numpy as np
import torch
from edge import Edge, Daily
from runtime import (
    Stream,
    PartialBase,
    choose,
    step,
    load_actor,
    tensor,
    ExecutionMemory,
)
from release import CHECKPOINTS, verify, sha, save, checked_lock
from scenarios import (
    Market,
    Split,
    TargetLedger,
    init_spent,
    batches,
    day_tape,
    RUN as HERE,
    DATA_ROOT,
)


def apply(t, led, mem, stream, act, key, target):
    go = act == 0
    d, j = divmod(t, 78)
    px = led.m["fill"][(led.day + d)[:, None], j, led.pool]
    before = led.q.copy()
    valu = before * px
    nav = led.cash + valu.sum(1)
    post, _, _, blocked, filled = led.apply_decision(t, go, target, np.ones_like(go))
    delta = (led.q - before) * px / nav[:, None]
    fee = 0.0005 * np.abs(delta).sum(1)
    assert not blocked.any()
    mem.record(t, act, filled, delta, fee)
    stream.append(
        tensor(filled),
        tensor(np.where(filled[:, None], key, 0)),
        tensor(post.astype("f4")),
    )
    return filled, fee * nav


CUTS = (0.0, 0.75)


def stats(v):
    return dict(
        n=len(v),
        net=float(v[:, 0].mean()),
        hold=float(v[:, 1].mean()),
        mdd=float(v[:, 2].mean()),
        risk=int((v[:, 2] > v[:, 3] + 1e-10).sum()),
        fills=int(v[:, 4].sum()),
        overflow=int(v[:, 5].sum()),
        new_fills=int(v[:, 6].sum()),
    )


@torch.inference_mode()
def run(mode, span, weights_dir):
    verify()
    torch.set_num_threads(1)
    base = PartialBase()
    head = load_actor()
    m = Market()
    s = Split(mode)
    edge = Edge(Daily(m.panel), weights_dir / "edge.npz")
    prior = init_spent(s, m, mode)
    dates = m.panel["dates"]
    if mode == "validation":
        cuts = [1e6, *CUTS]
        longids = np.load(
            (DATA_ROOT / "frequency_sft_timing_ppo_20261208")
            / "long_validation_ids.npy"
        )
        if span == "ten":
            assert np.all(dates[s.days[longids]] >= "2025-11-01") and np.all(
                dates[s.days[longids] + 9] <= "2025-12-31"
            )
            ext = tuple(
                np.load(
                    (DATA_ROOT / "frequency_sft_timing_ppo_20261208")
                    / "validation_market"
                    / f,
                    mmap_mode="r",
                )
                for f in ("lookup.npy", "features.npy")
            )
            todo = [(10, longids, ext)]
        else:
            ids = np.flatnonzero(
                (dates[s.days] >= "2025-11-01")
                & (dates[s.days + s.h - 1] <= "2025-12-31")
                & ~np.isin(np.arange(len(s.h)), longids)
            )
            todo = [(h, ii, None) for h, ii in batches(s, ids, 150)]
    else:
        cuts = [checked_lock(weights_dir)["cut_pp"]]
        todo = [(h, ii, None) for h, ii in batches(s, np.arange(len(s.h)), 240)]
    out = []
    accounts = []
    for h, ix, ext in todo:
        n = len(ix)
        nc = len(cuts)
        ids = np.tile(ix, nc)
        led = TargetLedger(m, s, ids)
        spent = prior[ids].copy()
        led.trades = spent.copy()
        st = Stream(base.base, len(ids))
        mem = ExecutionMemory(len(ids))
        extra = np.zeros(len(ids), int)
        for t in range(h * 78):
            day, j = divmod(t, 78)
            if j == 0:
                tape = np.tile(day_tape(m, s, ix, day, ext), (nc, 1, 1, 1))
                dev = tensor(tape)
            x, ok, key, tar = step(base, st, dev[:, j], tape[:, j], t, led, mem)
            act = np.where(
                ok & (t >= mem.until), choose(head(tensor(x)).cpu().numpy()), 1
            )
            added = edge.override(act, key, tar, t, led, mem, np.repeat(cuts, n))
            filled, _ = apply(t, led, mem, st, act, key, tar)
            extra += added & filled
        out.append(
            np.column_stack(
                (
                    led.nav - 1,
                    led.hnav - 1,
                    led.mdd,
                    led.ddlim,
                    led.trades - spent,
                    np.maximum(led.trades - led.annual, 0),
                    extra,
                )
            ).reshape(nc, n, 7)
        )
        accounts.extend(ix)
        print(mode, span, h, len(accounts), flush=True)
    v = np.concatenate(out, axis=1)
    assert len(np.unique(accounts)) == len(accounts)
    if mode == "test":
        assert len(accounts) == 2000
    path = HERE / (mode + "_" + span)
    np.savez_compressed(path.with_suffix(".npz"), ids=accounts, v=v, h=s.h[accounts])
    save(path.with_suffix(".json"), [stats(a) for a in v])


def select():
    data = {
        k: json.loads((HERE / ("validation_" + k + ".json")).read_text())
        for k in ("short", "ten")
    }
    scores = []
    for j, cut in enumerate(CUTS, 1):
        excess = sum(max(0, z[j]["overflow"] - z[0]["overflow"]) for z in data.values())
        risk = sum(
            max(0, z[j]["risk"] - z[0]["risk"]) / z[j]["n"]
            + max(0, z[j]["mdd"] - z[0]["mdd"])
            for z in data.values()
        )
        gain = sum((z[j]["net"] - z[0]["net"]) / 2 for z in data.values())
        scores.append(
            dict(cut_pp=cut, extra_overflow=excess, risk_increase=risk, net_gain=gain)
        )
    chosen = min(
        scores, key=lambda x: (x["extra_overflow"], x["risk_increase"], -x["net_gain"])
    )
    payload = dict(
        **chosen,
        candidates=scores,
        parent=sha(CHECKPOINTS / "timing.pt"),
        edge=sha(HERE / "edge.npz"),
        sizer=sha(CHECKPOINTS / "sizer.pt"),
        offset=0.0,
    )
    # This manifest is the complete identity of the composed policy.
    (HERE / "locked_policy.json").write_text(
        json.dumps(payload, sort_keys=True, indent=2)
    )
    save(
        HERE / "selection.json",
        dict(**payload, sha256=sha(HERE / "locked_policy.json")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["select", "validation", "test"])
    parser.add_argument("span", nargs="?", choices=["short", "ten"], default="short")
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Evaluate weights fitted into PANDA_RUN_DIR",
    )
    args = parser.parse_args()
    if args.command != "validation" and args.span == "ten":
        parser.error("The ten-day cohort is available only for validation")
    if args.command == "select":
        select()
    else:
        run(args.command, args.span, HERE if args.refit else CHECKPOINTS)
