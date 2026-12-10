"""Independent fill/NAV reconciliation plus account-paired benchmarking."""

import csv
import gzip
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from replay import OUT, PROJECT, DATA, RULE
from release import CHECKPOINTS
from runtime import decoded

SFT = PROJECT / "conditional_frequency_sft_20261208/backtest1000_no_quota_gate"
NY = ZoneInfo("America/New_York")


def csvrows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(a, b):
    v = a - b
    return dict(
        diff_pp=float(v.mean() * 100),
        wins=int((v > 1e-10).sum()),
        ties=int((abs(v) <= 1e-10).sum()),
        losses=int((v < -1e-10).sum()),
    )


def main():
    import hashlib

    digest = hashlib.sha256(
        (CHECKPOINTS / "locked_policy.json").read_bytes()
    ).hexdigest()
    old = {r["account"]: r for r in csvrows(SFT / "accounts.csv")}
    reference = {r["account"]: r for r in csvrows(DATA / "account_summary.csv")}
    old_daily = csvrows(SFT / "daily.csv")
    users = [
        json.loads(line) for line in (DATA / "accounts.jsonl").read_text().splitlines()
    ]
    with np.load(DATA / "market.npz") as f:
        p = dict(f)
    with np.load(DATA / "decision_grid.npz") as f:
        times = f["times"]
        uid = f["account_ids"]
        assert list(uid) == [u["id"] for u in users]
    sym = p["symbols"].tolist()
    dates = p["dates"][1:]
    daily_nav = np.zeros((len(dates), 1000))
    event_counts = np.zeros((len(dates), 4), int)
    daily_rkt = np.zeros(len(dates), int)
    empty_points = 0
    empty_signals = 0
    empty_duplicates = 0
    empty_fills = 0
    acct = []
    prop_k = Counter()
    exe_k = Counter()
    largest_nav_err = 0.0
    largest_fee_err = 0.0
    largest_dd_err = 0.0
    repeat_total = 0
    with gzip.open(OUT / "executions.csv.gz", "wt") as fout:
        tradeout = csv.writer(fout)
        tradeout.writerow(
            [
                "account",
                "decision_ny",
                "fill_ny",
                "target_code",
                "target_portfolio",
                "fee_usd",
                "post_fill_nav_usd",
            ]
        )
        for first in (0, 500):
            last = first + 500
            folder = OUT / f"part_{first:04}_{last:04}"
            complete = json.loads((folder / "complete.json").read_text())
            assert (
                complete["execution_rule"] == RULE
                and complete["quota_enforced"] is False
            )
            assert complete["model_sha256"] == digest
            assert (
                complete["sizer_sha256"]
                == hashlib.sha256((CHECKPOINTS / "sizer.pt").read_bytes()).hexdigest()
            )
            assert (
                complete["low_offset"]
                == json.loads((CHECKPOINTS / "locked_policy.json").read_text())[
                    "offset"
                ]
            )
            assert complete["days"] == len(dates) and complete["accounts"] == 500
            with np.load(folder / "accounts.npz") as f:
                res = dict(f)
            np.testing.assert_array_equal(res["ids"], uid[first:last])
            subset = users[first:last]
            syms = res["pools"]
            cols = np.array([[sym.index(s) for s in pool] for pool in syms])
            q = np.array([u["initial_shares"] for u in subset], float)
            cash = np.array([u["initial_cash"] for u in subset], float)
            nav0 = res["capital"]
            annual = np.array([u["annual_leg_budget"] for u in subset])
            phase = np.array([u["frequency_phase"] for u in subset])
            fees = np.zeros(500)
            last_target = np.full((500, 11), np.nan)
            events = np.zeros(500, int)
            peak = nav0.copy()
            dd = np.zeros(500)
            rkt = syms == "RKT"
            assert np.all(rkt.sum(1) == 1)
            for day, date in enumerate(dates, 1):
                counts = np.zeros(4, int)
                with np.load(folder / f"day_{day:03}.npz") as f:
                    codes = f["code"]
                    states = f["outcome"]
                    repeat = f["same_target_hold"]
                    navs = f["nav"]
                    ending = f["end_weights"]
                assert np.array_equal((states > 0) | repeat, codes[:, :, 0] != 0)
                assert not (repeat & (states > 0)).any()
                repeat_total += int(repeat.sum())
                nk = np.zeros(states.shape, "u1")
                # First field is a base-12 list of nonzero component positions.
                power = 1
                for _ in range(11):
                    nk += (codes[:, :, 0] // power) % 12 > 0
                    power *= 12
                prop_k.update(
                    {i: int(x) for i, x in enumerate(np.bincount(nk[states > 0])) if x}
                )
                exe_k.update(
                    {i: int(x) for i, x in enumerate(np.bincount(nk[states == 1])) if x}
                )
                counts += np.bincount(states.ravel(), minlength=4)
                for j in range(78):
                    t = (day - 1) * 78 + j
                    px = p["fill"][day, j, cols].astype(float)
                    cl = p["bars"][day, j, :, 3][cols].astype(float)
                    val = q * px
                    nav = cash + val.sum(1)
                    peak = np.maximum(peak, nav)
                    dd = np.maximum(dd, 1 - nav / peak)
                    allowed = annual
                    empty = events >= annual
                    empty_points += int(empty.sum())
                    empty_signals += int((empty & (codes[j, :, 0] != 0)).sum())
                    empty_duplicates += int((empty & repeat[j]).sum())
                    empty_fills += int((empty & (states[j] == 1)).sum())
                    assert not (states[j] == 2).any()
                    raw = np.flatnonzero(codes[j, :, 0] != 0)
                    if len(raw):
                        proposed = decoded(codes[j, raw])
                        prev = last_target[raw]
                        same = (
                            (np.abs(prev - proposed) <= 1e-8)
                            & ((prev > 0) == (proposed > 0))
                        ).all(1)
                        np.testing.assert_array_equal(same, repeat[j, raw])
                    idx = np.flatnonzero(states[j] == 1)
                    if len(idx):
                        targets = decoded(codes[j, idx])
                        last_target[idx] = targets
                        delta_q = q[idx].copy()
                        # Solve post-fee self-financing NAV by iterating in USD.
                        after = nav[idx].copy()
                        for _ in range(7):
                            after = nav[idx] - 0.0005 * np.abs(
                                after[:, None] * targets[:, :10] - val[idx]
                            ).sum(1)
                        q[idx] = after[:, None] * targets[:, :10] / px[idx]
                        cash[idx] = after * targets[:, -1]
                        actualfees = 0.0005 * (np.abs(q[idx] - delta_q) * px[idx]).sum(
                            1
                        )
                        fees[idx] += actualfees
                        events[idx] += 1
                        stamp = int(times[t])
                        decision = datetime.fromtimestamp(stamp, NY).isoformat()
                        fill = datetime.fromtimestamp(stamp + 60, NY).isoformat()
                        for rr, k in enumerate(idx):
                            alloc = dict(zip([*syms[k], "CASH"], targets[rr]))
                            tradeout.writerow(
                                [
                                    uid[first + k],
                                    decision,
                                    fill,
                                    json.dumps(codes[j, k].tolist()),
                                    json.dumps(
                                        {
                                            k: round(v, 9)
                                            for k, v in alloc.items()
                                            if v > 0
                                        }
                                    ),
                                    actualfees[rr],
                                    after[rr],
                                ]
                            )
                    nv = cash + (q * cl).sum(1)
                    peak = np.maximum(peak, nv)
                    dd = np.maximum(dd, 1 - nv / peak)
                    largest_nav_err = max(
                        largest_nav_err, float(abs(nv - navs[j]).max())
                    )
                assert np.all(navs > 0)
                np.testing.assert_allclose(
                    ending, np.column_stack([q * cl, cash]) / nv[:, None], atol=1e-8
                )
                daily_nav[day - 1, first:last] = navs[-1] / nav0
                event_counts[day - 1] += counts
                daily_rkt[day - 1] += (ending[:, :10][rkt] > 1 - 1e-7).sum()
            largest_fee_err = max(
                largest_fee_err, float(abs(fees - res["fees_usd"]).max())
            )
            largest_dd_err = max(largest_dd_err, float(abs(dd - res["mdd"]).max()))
            np.testing.assert_array_equal(events, res["rebalances"])
            assert (
                largest_nav_err < 1e-4
                and largest_fee_err < 1e-4
                and largest_dd_err < 1e-9
            )
            for k, u in enumerate(subset):
                name = u["id"]
                o = old[name]
                b = reference[name]
                w = res["final_weights"][k]
                for a, v in [
                    ("hold", res["hold"][k]),
                    ("hold_mdd", res["hold_mdd"][k]),
                    ("user", float(b["user_net_return"])),
                ]:
                    assert abs(float(o[a]) - v) < 1e-9
                tar = [*u["pool"], "CASH"]
                final_mix = {s: round(x, 9) for s, x in zip(tar, w) if x > 0}
                acct.append(
                    dict(
                        account=name,
                        ppo=res["net"][k],
                        sft=float(o["new_sft"]),
                        hold=res["hold"][k],
                        user=float(b["user_net_return"]),
                        ppo_mdd=res["mdd"][k],
                        sft_mdd=float(o["new_sft_mdd"]),
                        hold_mdd=res["hold_mdd"][k],
                        user_mdd=float(b["actual_max_drawdown"]),
                        initial_capital_usd=nav0[k],
                        risk_budget=res["ddlim"][k],
                        rebalance_budget=int(res["budget"][k]),
                        executed=int(events[k]),
                        trade_proposals=int(res["totals"][k, 1:].sum()),
                        blocked=int(res["totals"][k, 2]),
                        legs=int(res["legs"][k]),
                        fees_usd=fees[k],
                        sft_events=int(o["executed"]),
                        user_events=int(b["fills"]),
                        final_cash=w[-1],
                        final_rkt=w[:10][rkt[k]][0],
                        final_weights=json.dumps(final_mix),
                    )
                )
    writecsv(OUT / "accounts.csv", acct)

    def col(k):
        return np.array([r[k] for r in acct])

    summary = {}
    comparisons = {}
    for method, event in [
        ("ppo", "executed"),
        ("sft", "sft_events"),
        ("hold", None),
        ("user", "user_events"),
    ]:
        v = col(method)
        risk = col(method + "_mdd")
        e = col(event) if event else np.zeros_like(v)
        summary[method] = dict(
            mean=float(v.mean()),
            median=float(np.median(v)),
            mean_mdd=float(risk.mean()),
            worst_mdd=float(risk.max()),
            gainers=int((v > 0).sum()),
            risk_excess=int((risk > col("risk_budget") + 1e-10).sum()),
            trades=int(e.sum()),
            freq_excess=int((e > col("rebalance_budget")).sum()),
            # SFT's unconstrained executions can exceed the budget; other policies honor it.
            relative_utility_pct=float(
                100
                * (
                    v
                    - col("hold")
                    - np.maximum(0, risk - col("risk_budget"))
                    + np.maximum(0, col("hold_mdd") - col("risk_budget"))
                    - 0.001 * np.maximum(0, e - col("rebalance_budget"))
                ).mean()
            ),
        )
        if method != "ppo":
            comparisons[method] = score(col("ppo"), v)
    daily = []
    for d, ref in enumerate(old_daily):
        assert ref["date"] == dates[d]
        daily.append(
            dict(
                date=ref["date"],
                ppo=float(daily_nav[d].mean()),
                sft=float(ref["new_sft"]),
                hold=float(ref["hold"]),
                user=float(ref["user"]),
                rebalances=int(event_counts[d, 1]),
                rkt=int(daily_rkt[d]),
            )
        )
    writecsv(OUT / "daily.csv", daily)
    for method in summary:
        assert abs(daily[-1][method] - 1 - summary[method]["mean"]) < 1e-8
    total = event_counts.sum(0)
    assert (
        sum(total) == 16302000
        and total[1] == col("executed").sum()
        and total[2] == col("blocked").sum()
    )
    pos = col("rebalance_budget") > 0
    result = dict(
        ppo_sha256=digest,
        quota_enforced=False,
        excess_trades=int(
            np.maximum(col("executed") - col("rebalance_budget"), 0).sum()
        ),
        execution_rule=RULE,
        same_target_hold=repeat_total,
        period=[str(dates[0]), str(dates[-1])],
        days=len(dates),
        accounts=len(acct),
        decision_points=int(total.sum()),
        summary=summary,
        comparison=comparisons,
        outcomes=total.tolist(),
        trade_components=dict(sorted(prop_k.items())),
        executed_components=dict(sorted(exe_k.items())),
        freq_positive=int(pos.sum()),
        positive_budget_vs_hold=score(col("ppo")[pos], col("hold")[pos]),
        active=int((col("executed") > 0).sum()),
        fees=float(col("fees_usd").sum()),
        legs=int(col("legs").sum()),
        final_all_cash=int((col("final_cash") >= 1 - 1e-7).sum()),
        final_all_rkt=int(daily_rkt[-1]),
        daily_peak_all_rkt=int(daily_rkt.max()),
        final_mean_rkt=float(col("final_rkt").mean()),
        max_nav_diff_usd=largest_nav_err,
        max_fees_diff_usd=largest_fee_err,
        max_dd_diff=largest_dd_err,
    )
    assert result["excess_trades"] == empty_fills and int(total[2]) == 0
    result["mean_fees_pct_initial_capital"] = float(
        100 * np.mean(col("fees_usd") / col("initial_capital_usd"))
    )
    result["top_10_share_of_trades"] = float(
        np.sort(col("executed"))[-10:].sum() / max(1, col("executed").sum())
    )
    result["median_executions"] = float(np.median(col("executed")))
    result["zero_remaining_points"] = empty_points
    result["zero_remaining_raw_trade"] = empty_signals
    result["zero_remaining_repeat"] = empty_duplicates
    result["zero_remaining_fills"] = empty_fills
    (OUT / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
