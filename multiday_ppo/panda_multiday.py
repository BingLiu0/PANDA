"""Streaming inference for the published multi-day PPO policy."""

from types import SimpleNamespace
import numpy as np
import torch

from edge import Daily, Edge
from runtime import (
    PartialBase,
    ExecutionMemory,
    Stream,
    load_actor,
    step,
    choose,
    tensor,
)
from release import CHECKPOINTS, checked_lock
from panda_inference import weights


class ComposedPolicy:
    """Model and frozen threshold; the caller owns the sequence and ledger."""

    def __init__(self, daily, weights_dir=CHECKPOINTS):
        lock = checked_lock(weights_dir)
        self.parent = PartialBase()
        self.actor = load_actor()
        self.edge = Edge(daily, weights_dir / "edge.npz")
        self.cut = lock["cut_pp"]

    @torch.inference_mode()
    def decide(self, stream, features, host_features, t, ledger, memory, cut=None):
        x, valid, code, target = step(
            self.parent, stream, features, host_features, t, ledger, memory
        )
        action = np.where(
            valid & (t >= memory.until), choose(self.actor(tensor(x)).cpu().numpy()), 1
        )
        extra = self.edge.override(
            action, code, target, t, ledger, memory, self.cut if cut is None else cut
        )
        return action, code, target, extra, valid, x


class PortfolioPolicy:
    """All rows keep the same account, symbol order and market clock across calls."""

    def __init__(self, pools, daily):
        if not isinstance(daily, Daily):
            raise TypeError("Expected Daily market history")
        pools = np.asarray(pools)
        if (
            pools.ndim != 2
            or pools.shape[1] != 10
            or not len(pools)
            or any(len(set(row)) != 10 for row in pools)
        ):
            raise ValueError("Expected ten distinct stock symbols per account")
        self.n = len(pools)
        self.symbols, inverse = np.unique(pools, return_inverse=True)
        self.pool = inverse.reshape(pools.shape)
        self.model = ComposedPolicy(daily)
        self.stream = Stream(self.model.parent.base, self.n)
        self.memory = ExecutionMemory(self.n)
        self.last_target = np.full((self.n, 11), np.nan)
        self.t = 0
        self.pending = None
        self.previous_visible = None
        self.date = None

    @torch.inference_mode()
    def predict(
        self,
        market,
        current_weights,
        trading_date,
        annual_budget,
        used_budget,
        max_drawdown_limit,
        current_drawdown,
        historical_max_drawdown,
        visible_prices,
        daily=None,
    ):
        """Start the sequence at 09:30 NY. Replace daily history on subsequent opens if needed."""
        if self.pending is not None:
            raise RuntimeError("Missing feedback for the preceding decision")
        date = np.datetime64(trading_date, "D")
        if np.isnat(date) or (
            self.date is not None
            and (date <= self.date if self.t % 78 == 0 else date != self.date)
        ):
            raise ValueError("Unexpected trading session for this decision")
        n = self.n
        market = np.ascontiguousarray(market, dtype="f4")
        px = np.asarray(visible_prices, dtype=float)
        if market.shape != (n, 10, 59) or not np.isfinite(market).all():
            raise ValueError("Expected finite five-minute market features [N,10,59]")
        if px.shape != (n, 10) or not np.isfinite(px).all() or (px <= 0).any():
            raise ValueError("Expected positive observable prices [N,10]")
        w = weights(current_weights, n)
        annual, spent, limit, current, seen = [
            np.broadcast_to(np.asarray(a, float), (n,))
            for a in (
                annual_budget,
                used_budget,
                max_drawdown_limit,
                current_drawdown,
                historical_max_drawdown,
            )
        ]
        if (
            not np.isfinite([annual, spent, limit, current, seen]).all()
            or (np.stack([annual, spent, limit, current, seen]) < 0).any()
            or (np.stack([annual, spent]) % 1 != 0).any()
            or (np.maximum(limit, seen) > 1).any()
            or (current > seen + 1e-7).any()
        ):
            raise ValueError("Invalid rebalance budgets or drawdown fractions")
        if daily is not None:
            if not isinstance(daily, Daily) or self.t % 78:
                raise ValueError("Replace Daily at the open of a session")
            self.model.edge.daily = daily
        history = self.model.edge.daily
        if str(date) not in history.days or not set(self.symbols) <= set(
            history.stocks
        ):
            raise ValueError("Daily history does not cover this date or symbol pool")
        shock = (
            (np.max(np.abs(px / self.previous_visible - 1), axis=1) >= 0.01)
            if self.t % 78
            else np.zeros(n, bool)
        )
        g = 4 * np.column_stack([limit, seen, current, limit - seen])
        ledger = SimpleNamespace(
            annual=annual,
            trades=spent,
            ddlim=limit,
            m={"dates": np.array([str(date)]), "symbols": self.symbols},
            day=np.full(n, -(self.t // 78)),
            pool=self.pool,
            price_shock=shock,
            last_filled_target=self.last_target,
            observe=lambda t: (w, g, None),
        )
        action, key, target, extra, _, _ = self.model.decide(
            self.stream, tensor(market), market, self.t, ledger, self.memory
        )
        trade = action == 0
        code = np.where(trade[:, None], key, 0)
        self.pending = (action.copy(), code.copy(), target.copy())
        self.date = date
        self.previous_visible = px.copy()
        return dict(
            trade=trade,
            code=code,
            target_weights=np.where(trade[:, None], target, w),
            supplemental=extra,
        )

    @torch.inference_mode()
    def observe_fill(self, filled, post_weights, stock_delta_over_nav):
        """Signed actual stock trade values divided by NAV immediately before execution."""
        if self.pending is None:
            raise RuntimeError("Call predict before reporting an execution")
        action, code, target = self.pending
        filled = np.asarray(filled, bool)
        delta = np.asarray(stock_delta_over_nav, float)
        post = weights(post_weights, self.n)
        if (
            filled.shape != (self.n,)
            or (filled & (action != 0)).any()
            or delta.shape != (self.n, 10)
            or not np.isfinite(delta).all()
            or np.any(delta[~filled] != 0)
        ):
            raise ValueError("Invalid fill feedback")
        self.memory.record(self.t, action, filled, delta, 0.0005 * np.abs(delta).sum(1))
        self.stream.append(
            tensor(filled),
            tensor(np.where(filled[:, None], code, 0)),
            tensor(post.astype("f4")),
        )
        self.last_target[filled] = target[filled]
        self.t += 1
        self.pending = None
