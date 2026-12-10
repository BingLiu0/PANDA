"""Whole-account continuous replay of the locked PPO policy, with a five-session observation clock."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from release import CHECKPOINTS, sha
from edge import Daily
from runtime import Stream, ExecutionMemory, tensor
from panda_multiday import ComposedPolicy
from scenarios import (
    DATA_ROOT as PROJECT,
    RUN,
    Market,
    TargetLedger as Ledger,
    RULE,
    market_day,
)

OUT = RUN / "backtest"
DATA = PROJECT / "retail_backtest_1000_20260101_20261031"
CACHE = (
    PROJECT
    / "retail_sft_p52_20261201/gate_v2/multicomponent/account_open_v1/ar_generator/replay_market.npy"
)
HOLD, EXECUTED, FREQUENCY_BLOCKED, NO_FILL = range(4)
ARM = "multiday_ppo"


@torch.inference_mode()
def main(first, last):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = OUT / f"part_{first:04}_{last:04}"
    out.mkdir(exist_ok=True, parents=True)
    mark = out / "complete.json"
    if mark.exists():
        raise FileExistsError(mark)
    digest = sha(CHECKPOINTS / "locked_policy.json")
    model = ComposedPolicy(Daily(Market().panel))
    parent = model.parent
    edge_fills = np.zeros(last - first, int)
    parent.record_candidates = True
    users = [json.loads(x) for x in (DATA / "accounts.jsonl").read_text().splitlines()][
        first:last
    ]
    ids = np.array([u["id"] for u in users])
    n = len(ids)
    with np.load(DATA / "market.npz") as f:
        p = dict(f)
    with np.load(DATA / "decision_grid.npz") as f:
        assert np.array_equal(ids, f["account_ids"][first:last])
        hold = f["hold_nav"][:, first:last]
        times = f["times"]
    days = len(p["dates"]) - 1
    slots = 78
    assert days == 209 and len(times) == days * slots
    np.testing.assert_array_equal(
        times, (p["opening"][1:, None] + np.arange(slots) * 300).ravel()
    )
    syms = p["symbols"].tolist()
    pool = np.array([[syms.index(x) for x in u["pool"]] for u in users])
    nav0 = np.array([u["initial_nav"] for u in users])

    def field(name):
        return np.array([u[name] for u in users])

    split = SimpleNamespace(
        pool=pool,
        days=np.ones(n, int),
        dd=field("max_drawdown"),
        annual=field("annual_leg_budget"),
        phase=field("frequency_phase"),
        h=np.full(n, days),
        z={"initial": field("initial_weights")},
    )
    led = Ledger(SimpleNamespace(panel=p), split, np.arange(n))
    np.testing.assert_allclose(
        led.q * nav0[:, None], field("initial_shares"), rtol=1e-8, atol=1e-8
    )
    led.q0 = field("initial_shares") / nav0[:, None]
    led.q = led.q0.copy()
    led.c0 = field("initial_cash") / nav0
    led.cash = led.c0.copy()
    fr = np.load(CACHE, mmap_mode="r")
    assert fr.shape == (days, slots, len(syms), 48)
    batches = [
        np.arange(i, i + 10).clip(max=len(syms) - 1) for i in range(0, len(syms), 10)
    ]
    stream = Stream(parent.base, n)
    mem = ExecutionMemory(n)
    fees = np.zeros(n)
    totals = np.zeros((n, 4), int)
    dd_reconcile = 0.0
    ff = np.arange(n)
    budget_band = np.digitize(led.annual, [1, 4, 25, 101])
    candidate_counts = np.zeros((5, 2, 3, 2, 2, 4), dtype="int64")
    for d in range(days):
        panels = np.concatenate(
            [market_day(p, d + 1, cols) for cols in batches], axis=1
        )[:, : len(syms)].astype("f4")
        day_m = np.concatenate([np.arcsinh(panels), fr[d]], axis=2)
        feats = tensor(np.ascontiguousarray(day_m[:, pool]))
        day_codes = np.zeros((slots, n, 3), dtype="i8")
        outcomes = np.zeros((slots, n), dtype="u1")
        navs = np.empty((slots, n), dtype="f8")
        repeated = np.zeros((slots, n), bool)
        for slot in range(slots):
            t = d * slots + slot
            w, g, remaining = led.observe(t)
            g[:, 9] = ((d % 5) * slots + slot) / (5 * slots)
            g[:, 10] = 1.0
            decision, key, target, supplemental, valid, x = model.decide(
                stream, feats[slot], day_m[slot, pool], t, led, mem
            )
            go = decision == 0
            key = np.where(go[:, None], key, 0)
            px = p["fill"][d + 1, slot, pool]
            q_before = led.q.copy()
            post, repeat, effective, blocked, executed = led.apply_decision(
                t, go, target, np.ones_like(go)
            )
            edge_fills += supplemental & executed
            if parent.candidate_trace is not None:
                ids_step, raw_full, mode_step = parent.candidate_trace
                add = (x[ids_step, 18] < -0.200001).astype(int)
                final_full = (target[ids_step, :10].max(1) >= 1 - 1e-8).astype(int)
                stage = np.where(
                    executed[ids_step] & ~supplemental[ids_step],
                    2,
                    np.where(valid[ids_step], 1, 0),
                )
                np.add.at(
                    candidate_counts,
                    (
                        budget_band[ids_step],
                        add,
                        stage,
                        raw_full.astype(int),
                        final_full,
                        mode_step,
                    ),
                    1,
                )
            repeated[slot] = repeat
            can = effective & ~blocked
            stock_delta = (led.q - q_before) * px
            current_nav = (
                led.cash + (led.q * px).sum(1) + 0.0005 * np.abs(stock_delta).sum(1)
            )
            normalized = stock_delta / current_nav[:, None]
            mem.record(
                t, decision, executed, normalized, 0.0005 * np.abs(normalized).sum(1)
            )
            fees += np.abs(stock_delta).sum(1) * 0.0005
            status = np.where(
                blocked,
                FREQUENCY_BLOCKED,
                np.where(executed, EXECUTED, np.where(effective, NO_FILL, HOLD)),
            )
            assert not blocked.any() and np.all(~executed | can)
            assert np.array_equal(key[:, 0] != 0, go)
            assert (
                np.isfinite(post).all()
                and post.min() >= 0
                and abs(post.sum(axis=1) - 1).max() < 3e-6
            )
            dd_reconcile = max(
                dd_reconcile, float(abs(led.hnav * nav0 - hold[t]).max())
            )
            stream.append(
                tensor(executed),
                tensor(np.where(executed[:, None], key, 0)),
                tensor(post.astype("f4")),
            )
            day_codes[slot] = key
            outcomes[slot] = status
            navs[slot] = led.nav * nav0
            totals[ff, status] += 1
        assert dd_reconcile < 2e-6
        # End-of-session weights are marked to close, separate from the decision's target.
        v = np.column_stack([led.q * p["bars"][d + 1, -1, :, 3][pool], led.cash])
        end_w = v / v.sum(axis=1, keepdims=True)
        tmp = out / f"day_{d + 1:03}.temp.npz"
        dest = out / f"day_{d + 1:03}.npz"
        np.savez_compressed(
            tmp,
            code=day_codes,
            outcome=outcomes,
            same_target_hold=repeated,
            nav=navs,
            end_weights=end_w,
        )
        tmp.replace(dest)
        if d == 0 or (d + 1) % 10 == 0 or d + 1 == days:
            print(
                f"{d + 1}/{days} {p['dates'][d + 1]}   已调仓 {led.trades.sum()}   用时 {time.monotonic() - start:.1f}s",
                flush=True,
            )
    assert np.isfinite(navs).all() and np.allclose(led.nav, v.sum(axis=1))
    np.testing.assert_array_equal(totals[:, EXECUTED], led.trades)
    np.savez_compressed(
        out / "accounts.npz",
        ids=ids,
        net=led.nav - 1,
        hold=led.hnav - 1,
        mdd=led.mdd,
        hold_mdd=led.hdd,
        fees_usd=fees * nav0,
        legs=led.legs,
        rebalances=led.trades,
        budget=led.annual,
        ddlim=led.ddlim,
        totals=totals,
        final_weights=end_w,
        pools=np.array([u["pool"] for u in users]),
        capital=nav0,
    )
    assert candidate_counts[:, :, 2].sum() + edge_fills.sum() == led.trades.sum()
    np.save(out / "extra_fills.npy", edge_fills)
    (out / "candidates.json").write_text(
        json.dumps(
            dict(
                axes=[
                    "frequency_band",
                    "extra_proposal",
                    "0_duplicate_1_available_unfilled_2_filled",
                    "native_full_stock",
                    "adjusted_full_stock",
                    "adjustment_mode",
                ],
                counts=candidate_counts.tolist(),
            )
        )
    )
    mark.write_text(
        json.dumps(
            dict(
                quota_enforced=False,
                sft_sha256=sha(CHECKPOINTS / "sft.pt"),
                arm=ARM,
                execution_rule=RULE,
                accounts=n,
                days=days,
                decision_points=days * slots * n,
                model_sha256=digest,
                sizer_sha256=sha(CHECKPOINTS / "sizer.pt"),
                low_offset=0.0,
                max_hold_nav_error_usd=dd_reconcile,
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("start", type=int)
    args.add_argument("end", type=int)
    a = args.parse_args()
    main(a.start, a.end)
