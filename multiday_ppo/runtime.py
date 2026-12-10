"""Frozen multi-asset proposer, partial sizing, execute/wait PPO and fill memory."""

from types import SimpleNamespace
import math
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from release import CHECKPOINTS, verify

sys.path.insert(0, str(CHECKPOINTS.parents[1] / "frequency_timing_ppo"))
from _policy import (
    CODEC,
    FrequencyPolicy,
    Gate,
    Stream,
    decoded,
    inputs,
    parent_policy,
    proposal,
    same_target,
    tensor,
    yearpart,
)
from joint_codec import encode_shapes


def capture(parent, stream, dev, weights, t, led):
    slot = t % 78
    parent.base.index = t
    w = tensor(weights.astype("f4"))
    stream.predict(dev, w, slot)
    parent.captured.reference_codes = parent.base.reference_codes
    parent.captured.margin = parent.base.margin
    annual = tensor(led.annual.astype("f4"))
    rem = tensor(np.maximum(0, led.annual - led.trades).astype("f4"))
    cal = yearpart(led.m["dates"][led.day + t // 78])
    l, g, r = inputs(
        parent.captured,
        (dev[:, None], w[:, None], stream.no_action, stream.no_code, stream.no_weight),
        annual,
        rem[:, None],
        tensor(cal.astype("f4")),
    )
    g[:, 4] = slot / 77
    return l.half(), g.half(), r


class EnhancedPolicy(FrequencyPolicy):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Sequential(nn.Linear(37, 64), nn.SiLU(), nn.Linear(64, 18))
        self.asset_target = nn.Sequential(
            nn.Linear(34, 48), nn.SiLU(), nn.Linear(48, 2)
        )
        self.risk_adjust = nn.Linear(3, 16, bias=False)
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
        nn.init.zeros_(self.risk_adjust.weight)

    def adapt(self, l, g, risk):
        risk = (risk * 4).clamp(0, 4)
        features = torch.cat(
            (l, g[:, None].expand(-1, 11, -1), risk[:, None].expand(-1, 11, -1)), dim=2
        )
        return l + 0.25 * torch.tanh(self.adjust(features)), g + 0.25 * torch.tanh(
            self.risk_adjust(risk)
        )


class TimingPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = Gate("learned")
        self.parent.requires_grad_(False)
        self.update = nn.Sequential(nn.Linear(41, 64), nn.Tanh(), nn.Linear(64, 3))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, x):
        previous = self.parent(x[:, :33])
        # The two delay choices together carry the old policy's HOLD probability.
        return torch.stack(
            (
                previous,
                torch.full_like(previous, np.log(0.8)),
                torch.full_like(previous, np.log(0.2)),
            ),
            1,
        ) + 5 * torch.tanh(self.update(x))


class ExecutionMemory:
    def __init__(self, n):
        self.last = np.full(n, -10000)
        self.direction = np.zeros((n, 10))
        self.fee = np.zeros(n)
        self.size = np.zeros(n)
        self.until = np.zeros(n, int)

    def extend(self, x, t, w, target):
        delta = target[:, :10] - w[:, :10]
        size = np.abs(delta).sum(1)
        lag = t - self.last
        reversal = -np.minimum(self.direction * delta, 0).sum(1) / (
            np.linalg.norm(delta, axis=1) * np.linalg.norm(self.direction, axis=1)
            + 1e-8
        )
        return np.column_stack(
            (
                x,
                np.minimum(np.log1p(lag) / np.log(79), 2),
                lag <= 1,
                lag <= 3,
                lag <= 6,
                reversal,
                self.fee * 100,
                self.size,
                size * 0.0005 * 100,
            )
        ).astype("f4")

    def record(self, t, action, filled, delta, fee):
        self.until = np.where(action == 2, t + 3, self.until)
        self.last[filled] = t
        self.size[filled] = np.abs(delta[filled]).sum(1)
        self.direction[filled] = delta[filled]
        self.fee = self.fee * 0.9 + fee


def encode(w):
    w = np.maximum(w, 0.0)
    w = w / w.sum(1, keepdims=True)
    order = np.argsort(-w, axis=1, kind="stable")
    counts = (w > 0).sum(1)
    k = np.zeros((len(w), 3), "i8")
    for count in np.unique(counts):
        ix = np.flatnonzero(counts == count)
        oi = order[ix, :count]
        k[ix, 0] = ((oi + 1) * 12 ** np.arange(count)).sum(1)
        if count > 1:
            digits = encode_shapes(
                np.take_along_axis(w[ix], oi, 1),
                CODEC.books[count],
                transform=CODEC.selection[count]["transform"],
            )
            for col, start in ((1, 0), (2, 4)):
                dig = digits[:, start : start + 4]
                k[ix, col] = (dig * 256 ** np.arange(dig.shape[1])).sum(1)
    return k


def portfolio(w, original, mode):
    # 0,1,2 are quarter, half and complete adjustment to the native target.
    # 3 reduces equity exposure by half while preserving relative stock positions.
    f = np.array([0.25, 0.5, 1.0, 0.5])[mode, None]
    alt = original.copy()
    cash = mode == 3
    alt[cash] = 0.0
    alt[cash, -1] = 1.0
    return (1 - f) * w + f * alt


def size_features(l, g, risk, w, tar):
    m = np.clip(l[:, :10, 1:], -6, 6)
    delta = tar - w
    return np.column_stack(
        (
            g,
            risk,
            w[:, -1],
            tar[:, -1],
            w.max(1),
            tar.max(1),
            (w > 1e-6).sum(1) / 11,
            (tar > 1e-6).sum(1) / 11,
            np.abs(delta[:, :10]).sum(1),
            np.square(w).sum(1),
            (m * delta[:, :10, None]).sum(1),
            (m * w[:, :10, None]).sum(1),
        )
    ).astype("f4")


class Sizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(61))
        self.register_buffer("sd", torch.ones(61))
        self.body = nn.Sequential(
            nn.Linear(61, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.cls = nn.Linear(32, 4)
        self.val = nn.Linear(32, 4)

    def forward(self, x):
        h = self.body(((x - self.mu) / self.sd).clamp(-6, 6))
        return self.cls(h), self.val(h)


class PartialBase:
    def __init__(self):
        self.base = parent_policy()
        self.captured = SimpleNamespace(
            model=SimpleNamespace(predict=lambda batch: None)
        )
        z = torch.load(CHECKPOINTS / "sft.pt", map_location="cpu", weights_only=True)
        self.head = EnhancedPolicy().cuda().eval()
        self.head.load_state_dict(z["model"])
        cut = float(z["threshold"])
        self.logit_threshold = math.log(cut / (1 - cut))
        self.threshold = 1 / (1 + np.exp(1 - self.logit_threshold))
        z = torch.load(CHECKPOINTS / "sizer.pt", map_location="cpu", weights_only=True)
        self.size = Sizer().cuda().eval()
        self.size.load_state_dict(z["model"])
        self.last_t = None

    @torch.inference_mode()
    def propose(self, stream, market, weights, t, led):
        w, g, _ = led.observe(t)
        loc, glob, ref = capture(self, stream, market, w, t, led)
        risk = g[:, [0, 2, 1]] * 0.25
        l, gg = self.head.adapt(loc.float(), glob.float(), tensor(risk.astype("f4")))
        logit = self.head.logits(l, gg)
        native = logit.sigmoid() >= self.threshold
        day, slot = divmod(t, 78)
        # Additional decision opportunities arise at the open or at onset of a 1% five-minute move.
        if hasattr(led, "price_shock"):
            shock = led.price_shock
        elif slot:
            d = (led.day + day)[:, None]
            p = led.pool
            end = led.m["delayed"][d, slot - 1, p]
            pre = (
                led.m["delayed"][d, slot - 2, p]
                if slot > 1
                else led.m["bars"][d - 1, -1, p, 3]
            )
            shock = np.max(np.abs(end / pre - 1.0), 1) >= 0.01
        else:
            shock = np.zeros(len(w), bool)
        reset = (
            slot == 0
            or self.last_t != t - 1
            or not hasattr(self, "last_shock")
            or len(self.last_shock) != len(w)
        )
        fresh = shock if reset else (shock & ~self.last_shock)
        self.last_t = t
        self.last_shock = shock
        event = np.ones(len(w), bool) if slot == 0 else fresh
        go = native | tensor(event & (led.annual > 0) & (led.annual <= 24)).bool()
        k = torch.zeros_like(ref)
        self.extra = np.zeros((len(w), 8), "f4")
        if getattr(self, "record_candidates", False):
            self.candidate_trace = None
        if go.any():
            pos = go.cpu().numpy()
            nativecode = self.head.generator.policy(
                l[go], gg[go], ref[go], keys_only=True
            )[0]
            code = nativecode.cpu().numpy().copy()
            tar = decoded(code)
            ww = w[pos]
            x = size_features(
                loc[go].float().cpu().numpy(),
                glob[go].float().cpu().numpy(),
                risk[pos],
                ww,
                tar,
            )
            logits, values = self.size(tensor(x))
            mode = logits.argmax(1).cpu().numpy()
            if getattr(self, "record_candidates", False):
                self.candidate_trace = (
                    np.flatnonzero(pos),
                    tar[:, :10].max(1) >= 1 - 1e-8,
                    mode,
                )
            changed = mode != 2
            if changed.any():
                code[changed] = encode(
                    portfolio(ww[changed], tar[changed], mode[changed])
                )
            k[go] = tensor(code).long()
            vv = values.cpu().numpy()
            self.extra[pos] = np.column_stack((vv, np.eye(4)[mode])).astype("f4")
        return logit - self.logit_threshold, go, k


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = TimingPolicy().requires_grad_(False)
        self.register_buffer("mu", torch.zeros(49))
        self.register_buffer("sd", torch.ones(49))
        self.delta = nn.Sequential(nn.Linear(49, 48), nn.Tanh(), nn.Linear(48, 2))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.cost = nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))

    def forward(self, x):
        old = self.anchor(x[:, :41])
        a = old[:, 0] - torch.logsumexp(old[:, 1:], 1)
        annual = torch.expm1(7 * x[:, 4])
        rem = x[:, 7] * annual.clamp_min(1)
        new = x[:, 18] < -0.200001
        # New opportunities have a finite conservative prior. No gate on remaining allowance.
        a = torch.where(new, torch.full_like(a, -2.4), a)
        e = self.delta(((x - self.mu) / self.sd).clamp(-6, 6))
        val = (x[:, 41:45] * x[:, 45:49]).sum(1)
        dd = ((x[:, 1] - x[:, 0]) / 0.2).clamp(0.0, 4.0)
        depleted = (rem < 0.5).float()
        near = 1 - rem.clamp(0, 3) / 3
        costs = F.softplus(self.cost)
        a = (
            a
            + e[:, 0]
            + 0.65 * val.clamp(-4, 4)
            - (4.0 + costs[0]) * depleted
            - costs[1] * near
            - costs[2] * dd
        )
        wait = old[:, 1:] + torch.stack((e[:, 1], -e[:, 1]), 1) * 0.25
        return torch.cat((a[:, None], wait.log_softmax(1)), 1)


def choose(logits):
    # Binary decision compares total wait probability against execution.
    delay = 1 + logits[:, 1:].argmax(1)
    return np.where(logits[:, 0] >= np.logaddexp(logits[:, 1], logits[:, 2]), 0, delay)


def load_actor():
    model = Actor().cuda().eval()
    weights = torch.load(
        CHECKPOINTS / "timing.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(weights["model"], strict=True)
    return model


def step(b, st, dev, tape, t, led, mem):
    w, g, _ = led.observe(t)
    x, ok, key, tar = proposal(b, st, dev, tape, w, g, t, led)
    return np.column_stack((mem.extend(x, t, w, tar), b.extra)), ok, key, tar
