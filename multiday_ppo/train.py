"""Fit the incremental asset return and account advantage regressions on pre-2026 data."""

from edge import Daily, SLOT, HORIZONS, ridge
from runtime import verify
from release import CHECKPOINTS, save, sha
from scenarios import Market, Split, post_fee, RUN as HERE
import numpy as np


class TrainingHistory(Daily):
    def asset_fit(self):
        dates = self.p["dates"]
        xx = []
        yy = []
        ww = []
        sample_days = []
        for d in range(61, len(dates) - 20):
            if dates[d] < "2024-06-01" or dates[d + 20] > "2025-05-31":
                continue
            p0 = self.p["fill"][d, SLOT].astype(float)
            p1 = self.p["at_open"][d + 5, SLOT]
            p2 = self.p["at_open"][d + 20, SLOT]
            ok = (
                self.valid[d]
                & (p0 > 0)
                & (p1 > 0)
                & (p2 > 0)
                & np.isfinite(p0 + p1 + p2)
            )
            if ok.sum() < 5:
                continue
            y = (0.35 * (p1[ok] / p0[ok] - 1) + 0.65 * (p2[ok] / p0[ok] - 1)).clip(
                -0.3, 0.3
            )
            xx.append(self.features[d, ok])
            yy.append(100 * (y - y.mean()))
            ww.extend([1 / len(y)] * len(y))
            sample_days.append(str(dates[d]))
        return ridge(
            np.concatenate(xx), np.concatenate(yy), np.array(ww), 0.40
        ), sample_days


def train():
    verify()
    m = Market()
    s = Split("train")
    daily = TrainingHistory(m.panel)
    daily.p = m.panel
    p = m.panel
    asset, alpha_days = daily.asset_fit()
    xx = []
    yy = []
    netdiff = []
    riskdiff = []
    dateids = []
    ids = []
    dates = p["dates"]
    # Counterfactual targets use the same account and stock pool in both arms.
    for d in np.unique(s.days):
        if (
            dates[d] < "2025-06-01"
            or d + 20 >= len(dates)
            or dates[d + 20] > "2025-10-31"
        ):
            continue
        sel = np.where((s.days == d) & (s.annual > 0) & (s.annual <= 24))[0]
        if not len(sel):
            continue
        for ix in np.array_split(sel, max(1, (len(sel) + 95) // 96)):
            pool = s.pool[ix]
            w0 = s.z["initial"][ix]
            prev = p["bars"][d - 1, -1, :, 3][pool]
            visible = p["delayed"][d, SLOT - 1, pool].astype(float)
            fill = p["fill"][d, SLOT, pool].astype(float)
            q = w0[:, :10] / np.where(prev > 0, prev, 1)

            def marked(price):
                v = np.column_stack((q * price, w0[:, -1]))
                return v / v.sum(1, keepdims=True).clip(1e-10)

            ok = (
                np.isfinite(prev + fill + visible).all(1)
                & (prev > 0).all(1)
                & (fill > 0).all(1)
                & (visible > 0).all(1)
            )
            ix, pool, q, w0, fill, visible = (
                ix[ok],
                pool[ok],
                q[ok],
                w0[ok],
                fill[ok],
                visible[ok],
            )
            if not len(ix):
                continue
            w = marked(visible)
            wf = marked(fill)
            x, _, target, valid = daily.propose(
                np.full(len(ix), d), pool, w, s.dd[ix], asset
            )
            fee = post_fee(wf, target)
            u = np.zeros(len(ix))
            nd = u.copy()
            rd = u.copy()
            for h, importance in zip(HORIZONS, (0.35, 0.65)):
                flat = p["bars"][d : d + h + 1, :, :, 3].reshape(-1, len(p["symbols"]))[
                    SLOT : SLOT + h * 78
                ]
                end = p["at_open"][d + h, SLOT]
                path = (
                    np.vstack((flat, end[None, :]))[:, pool].transpose(1, 0, 2)
                    / fill[:, None]
                )
                both = (wf[:, :10] + target[:, :10]) > 0
                coverage = (
                    p["count"][d : d + h + 1]
                    .reshape(-1, len(end))[SLOT : SLOT + h * 78][:, pool]
                    .transpose(1, 0, 2)
                )
                open_slots = (
                    np.arange(78)[None, :] < p["lengths"][d : d + h + 1, None]
                ).ravel()[SLOT : SLOT + h * 78]
                path = path[:, np.r_[open_slots, True]]
                coverage = coverage[:, open_slots]
                valid &= (
                    (~both)
                    | (
                        (np.isfinite(path) & (path > 0)).all(1)
                        & ((coverage > 0).mean(1) >= 0.90)
                    )
                ).all(1)
                path = np.nan_to_num(path, nan=1, posinf=1, neginf=1)

                def outcomes(weights, fac):
                    nav = (
                        np.einsum("nta,na->nt", path, weights[:, :10])
                        + weights[:, -1, None]
                    ) * fac[:, None]
                    dd = (
                        1 - nav / np.maximum(1, np.maximum.accumulate(nav, axis=1))
                    ).max(1)
                    return nav[:, -1] - 1, dd

                r0, dd0 = outcomes(wf, np.ones(len(ix)))
                r1, dd1 = outcomes(target, fee)
                penalty = 0.35 * (dd1 - dd0) + 1.5 * (
                    np.maximum(dd1 - s.dd[ix], 0) - np.maximum(dd0 - s.dd[ix], 0)
                )
                u += importance * (r1 - r0 - penalty)
                nd += importance * (r1 - r0)
                rd += importance * (dd1 - dd0)
            xx.extend(x[valid])
            yy.extend((100 * u[valid]).clip(-25, 25))
            netdiff.extend(nd[valid])
            riskdiff.extend(rd[valid])
            ids.extend(ix[valid])
            dateids.extend([str(dates[d])] * valid.sum())
    X = np.asarray(xx)
    y = np.asarray(yy)
    unique, inv, counts = np.unique(dateids, return_inverse=True, return_counts=True)
    print(
        "training rows, days, distinct accounts",
        len(X),
        len(unique),
        len(set(ids)),
        flush=True,
    )
    assert len(X) > 500 and len(unique) > 30 and len(set(ids)) == len(ids)
    weights = 1 / counts[inv]
    gate = ridge(X, y, weights, 0.30)
    net_fit = ridge(X, (100 * np.array(netdiff)).clip(-25, 25), weights, 0.30)
    np.savez(
        HERE / "edge.npz",
        **{
            f"{k}{i}": v
            for k, fit in [("a", asset), ("g", gate), ("r", net_fit)]
            for i, v in enumerate(fit)
        },
    )
    save(
        HERE / "fit.json",
        dict(
            parent=sha(CHECKPOINTS / "timing.pt"),
            asset_first=alpha_days[0],
            asset_last=alpha_days[-1],
            asset_days=len(alpha_days),
            training_accounts=len(y),
            first=unique[0],
            last=unique[-1],
            latest_label=str(dates[daily.days[unique[-1]] + 20]),
            days=len(unique),
            mean_net_pp=100 * float(np.mean(netdiff)),
            mean_mdd_delta_pp=100 * float(np.mean(riskdiff)),
            paired_positive=float(np.mean(y > 0)),
            mean_utility_pp=float(y.mean()),
            sha256=sha(HERE / "edge.npz"),
        ),
    )
    print((HERE / "fit.json").read_text(), flush=True)


if __name__ == "__main__":
    train()
