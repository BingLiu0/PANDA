"""Multi-day decision features and the supplementary 10:00 allocation."""

import numpy as np
from runtime import encode, decoded, same_target

SLOT = 6
HORIZONS = (5, 20)


def ridge(x, y, weights, shrink):
    weights = weights / weights.sum()
    mu = weights @ x
    sd = np.sqrt(weights @ ((x - mu) ** 2)).clip(0.0001)
    z = ((x - mu) / sd).clip(-4, 4)
    intercept = weights @ y
    beta = np.linalg.solve(
        (z.T * weights) @ z + shrink * np.eye(z.shape[1]),
        (z.T * weights) @ (y - intercept),
    )
    return np.r_[intercept, beta], mu, sd


def predict(fit, x):
    beta, mu, sd = fit
    return beta[0] + ((x - mu) / sd).clip(-4, 4) @ beta[1:]


class Daily:
    def __init__(self, panel):
        close = panel["bars"][
            np.arange(len(panel["dates"])), panel["lengths"].astype(int) - 1, :, 3
        ].astype(float)
        self._prepare(
            panel["dates"], panel["symbols"], close, panel["count"].sum(1) > 0
        )

    @classmethod
    def for_session(cls, date, symbols, prior_closes, prior_observed):
        """Last 61 completed sessions, chronological; observed means any valid print that day."""
        close = np.asarray(prior_closes, float)
        observed = np.asarray(prior_observed, bool)
        if close.shape != (61, len(symbols)) or observed.shape != close.shape:
            raise ValueError("Expected 61 preceding sessions by symbol")
        if len(set(symbols)) != len(symbols):
            raise ValueError("Symbol identifiers must be unique")
        obj = cls.__new__(cls)
        close = np.vstack((close, np.full((1, len(symbols)), np.nan)))
        observed = np.vstack((observed, np.zeros((1, len(symbols)), bool)))
        obj._prepare([None] * 61 + [str(date)], symbols, close, observed)
        return obj

    def _prepare(self, dates, symbols, close, observed):
        n, a = close.shape
        close = np.where((close > 0) & np.isfinite(close), close, np.nan)
        self.features = np.zeros((n, a, 6))
        self.valid = np.zeros((n, a), bool)
        self.vol = np.full((n, a), 0.03)
        for d in range(61, n):
            path = close[d - 61 : d]
            ok = np.isfinite(path).all(0)
            ok &= (observed[d - 20 : d]).sum(0) >= 18
            if not ok.any():
                continue
            v = path[:, ok]
            ret = np.diff(np.log(v), axis=0)
            vol = ret[-20:].std(0).clip(0.005, 0.12)
            momentum = np.stack([np.log(v[-1] / v[-1 - h]) for h in (1, 5, 20, 60)], 1)
            self.valid[d, ok] = True
            self.vol[d, ok] = vol
            self.features[d, ok] = np.column_stack(
                (momentum, vol, v[-1] / v[-20:].max(0) - 1)
            )
        self.days = {str(x): i for i, x in enumerate(dates)}
        self.stocks = {str(x): i for i, x in enumerate(symbols)}

    def propose(self, d, pool, w, limit, asset):
        valid = self.valid[d[:, None], pool]
        feats = self.features[d[:, None], pool]
        vol = self.vol[d[:, None], pool]
        score = predict(asset, feats)
        # Emphasize predictable relative returns, while diversifying residual uncertainty.
        merit = np.where(valid, score.clip(-4, 4) - 20 * vol, -np.inf)
        top = np.argsort(-merit, axis=1, kind="stable")[:, :4]
        pick = np.zeros_like(merit)
        np.put_along_axis(pick, top, 1.0, axis=1)
        pick *= valid
        alloc = pick * np.exp(0.22 * score.clip(-4, 4)) / vol
        alloc /= np.maximum(alloc.sum(1, keepdims=True), 1e-10)
        risk_scale = np.sqrt(20) * 1.65 * (vol * alloc).sum(1)
        equity = np.clip(limit / np.maximum(risk_scale, 0.01), 0.20, 0.98)
        z = np.column_stack((alloc * equity[:, None], 1 - equity))
        # One half-step keeps part of the current position even for a fully disjoint target.
        z = 0.5 * w + 0.5 * z
        valid_row = (valid.sum(1) >= 4) & ((w[:, :10] * (~valid)).sum(1) < 0.00001)
        code = encode(z)
        target = decoded(code)
        delta = target[:, :10] - w[:, :10]
        turn = np.abs(delta).sum(1)
        old_conc = (w[:, :10] ** 2).sum(1)
        new_conc = (target[:, :10] ** 2).sum(1)
        x = np.column_stack(
            (
                (delta * score).sum(1),
                np.einsum("na,naf->nf", delta, feats),
                old_conc - new_conc,
                w[:, -1] - target[:, -1],
                limit,
                turn,
                (w[:, :10] * vol).sum(1),
                (target[:, :10] * vol).sum(1),
            )
        )
        return x, code, target, valid_row & (turn > 0.06)


class Edge:
    def __init__(self, daily, weights):
        self.daily = daily
        with np.load(weights, allow_pickle=False) as z:
            self.asset, self.gate, self.net_fit = [
                tuple(z[k + str(i)] for i in range(3)) for k in ("a", "g", "r")
            ]

    def override(self, act, key, tar, t, led, mem, cut):
        n = len(act)
        override = np.zeros(n, bool)
        if t % 78 != SLOT:
            return override
        w, g, _ = led.observe(t)
        bal = led.annual - led.trades
        subset = np.flatnonzero(
            (act != 0) & (t >= mem.until) & (led.annual >= 1) & (led.annual <= 24)
        )
        if not len(subset):
            return override
        days = np.array(
            [self.daily.days[str(v)] for v in led.m["dates"][led.day[subset] + t // 78]]
        )
        symbols = np.array([self.daily.stocks[str(v)] for v in led.m["symbols"]])
        x, codes, targets, ok = self.daily.propose(
            days, symbols[led.pool[subset]], w[subset], led.ddlim[subset], self.asset
        )
        values = predict(self.gate, x)
        # Finite opportunity cost in percentage points. No post-decision budget veto.
        remaining = bal[subset]
        hurdle = (
            np.broadcast_to(cut, (n,))[subset]
            + 0.6 / np.sqrt(remaining.clip(1))
            + 15.0 * (remaining <= 0)
        )
        use = (
            ok
            & (predict(self.net_fit, x) > 0.0)
            & (values > hurdle)
            & ~same_target(led.last_filled_target[subset], targets)
        )
        s = subset[use]
        override[s] = True
        act[s] = 0
        key[s] = codes[use]
        tar[s] = targets[use]
        return override
