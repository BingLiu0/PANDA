"""Causal residual heads over the fixed native portfolio codec and the MAP policy."""
from pathlib import Path
import sys
import json
import math
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "A_multicomponent_50"
sys.path.insert(0, str(PREVIOUS))
from multi_policy import MultiPolicy
from structure import CountHead
from repair_model import FrozenA, cache
from envs import fit

def load_pt(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

def write(name, obj):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)

def dense(inp, hid, out, drop=.12):
    return nn.Sequential(nn.Linear(inp, hid), nn.LayerNorm(hid), nn.SiLU(),
                         nn.Dropout(drop), nn.Linear(hid, out))

def at(x, i):
    return x[torch.arange(len(i), device=i.device), i]

class Prior:
    def __init__(self):
        self.model = CountHead(103).cuda().eval()
        self.model.load_state_dict(load_pt(PREVIOUS / "best.pt"))
        self.cal = json.loads((PREVIOUS / "posterior.json").read_text())

    @torch.no_grad()
    def logp(self, x, slot):
        margin, cond = self.model(x.half())
        a, b = self.cal["opening"], self.cal["later"]
        is_open = slot == 0
        logit = torch.where(is_open, a["slope"], b["slope"]) * margin + torch.where(
            is_open, a["intercept"], b["intercept"])
        conditional = (cond * self.cal["conditional_inverse_temperature"]).log_softmax(1)
        return torch.cat([F.logsigmoid(-logit[:, None]),
                          F.logsigmoid(logit[:, None]) + conditional], 1)

def route_input(x, local, slot):
    w = local[:, :, 0].float()
    mem = local[:, :, -2].float()
    return torch.cat([x.float(), w.sort(descending=True).values, mem.topk(3).values,
                      (slot / 77.)[:, None], (slot == 0).float()[:, None]], 1)

class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.tower = dense(119, 80, 48, .18)
        self.out = nn.Linear(48, 7)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, original_count):
        z = self.out(F.silu(self.tower(x)))
        return z[:, 0] + x[:, 80], original_count + z[:, 1:]

def pointer_prior(old, h):
    p = old.pointers(h).log_softmax(1)
    seconds = []
    for i in range(11):
        left = torch.full((len(h),), i, device=h.device, dtype=torch.long)
        seconds.append(old.pointers(h, left).log_softmax(1))
    return p[:, :, 0], p[:, :, 1, None] + torch.stack(seconds, 1)

class AssetHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = dense(45, 48, 24)
        self.ctx = dense(119, 64, 32)
        self.features = dense(56, 48, 24)
        self.residual = nn.Linear(24, 19)
        nn.init.zeros_(self.residual.bias)
        nn.init.normal_(self.residual.weight, std=.01)

    def forward(self, route, local, one, pair):
        ctx = self.ctx(route)
        h = self.features(torch.cat((self.local(local.float()),
                         ctx[:, None].expand(-1, 11, -1)), 2))
        z = self.residual(h)
        singles = one.float() + z[:, :, 0]
        joint = pair.float() + z[:, :, 1, None] + z[:, None, :, 2]
        joint = joint + torch.bmm(z[:, :, 3:11], z[:, :, 11:19].transpose(1, 2)) / 8**.5
        joint = joint.masked_fill(torch.eye(11, device=z.device, dtype=torch.bool)[None], -1e4)
        return singles, joint

def weight_inputs(base, r, ctx, h, left, right):
    x, anchors, old = base.pair(r, ctx, h, left, right)
    # Inputs contain only portfolio choices previously executed, including past
    # all-in or two-position trades that shared one leg of today's pair.
    order = r["past_order"].long() - 1
    size, age = r["past_count"], r["age"]
    first = base.old.centers[r["past_byte"].long()]
    first = torch.where(size == 1, 1., first)
    values = ((order[:, :, 0] == left[:, None]) * first +
              (order[:, :, 1] == left[:, None]) * (1-first))
    opposite = ((order[:, :, 0] == right[:, None]) * first +
                (order[:, :, 1] == right[:, None]) * (1-first))
    valid = (age <= 64) & ((size == 1) | (size == 2))
    known = valid & ((values + opposite) > 0)
    by_age = age.long().masked_fill(~known, 66).argsort(1)[:, :3]
    part = torch.cat([v.gather(1, by_age) for v in
                     (values * known, opposite * known, age.float()/65, known.float())], 1)
    recent = values.gather(1, by_age)[:, 0]
    has = known.gather(1, by_age)[:, 0]
    w = r["asset"][:, :, 0].float()
    eq = torch.full_like(recent, .5)
    more = torch.stack([torch.where(has, recent, anchors[:, 0]), eq,
                        (at(w, left) + 1 - at(w, right)) / 2], 1)
    return torch.cat([x, part], 1), torch.cat([anchors, more], 1), old

class ByteHead(nn.Module):
    def __init__(self, centers, stable):
        super().__init__()
        self.register_buffer("centers", centers)
        self.register_buffer("stable", stable)
        self.net = dense(108, 96, 25)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = 2.
    def forward(self, x, anchors, prior):
        z = self.net(x.float())
        loc = (anchors.float() + .035*z[:, 9:17].tanh()).clamp(.5, 1.)
        scale = .00035 + .055*z[:, 17:].sigmoid()
        logits = -(self.centers[None, None] - loc[:, :, None]).abs() / scale[:, :, None]
        kernels = logits.masked_fill(~self.stable, -1e4).log_softmax(2)
        components = torch.cat([prior.float().log_softmax(1)[:, None], kernels], 1)
        return (components + z[:, :9].log_softmax(1)[:, :, None]).logsumexp(1)

def anneal(opt, epoch, lr):
    rate = lr * (.15 + .85*(1+math.cos(math.pi*(epoch-1)/49))/2)
    for g in opt.param_groups:
        g["lr"] = rate

def checkpoint(module, label):
    torch.save(module.state_dict(), OUT / (label + ".pt"))

def restore(module, label):
    module.load_state_dict(load_pt(OUT / (label + ".pt")))
    return module.cuda().eval()

