"""Separate residual SFT heads over the frozen causal E3 portfolio encoder and native decoder."""
from pathlib import Path
import hashlib
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from experiment import OLD  # resolves the project's original tokenizer imports
from model import ASSETS, CONTEXT, CausalAssetPointer

START = ROOT.parent / "runs/pointer_hard/best.pt"
START_SHA = "e7e77aa9cb8ec0c10b3e04bcce9fdecad4b28fa7bba0f7e34b063b47cc77bd06"


def adapter(inputs, outputs, hidden):
    net = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Dropout(.10), nn.Linear(hidden, outputs))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class SeparatePortfolioHeads(CausalAssetPointer):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        width = self.width
        self.gate_adapter = adapter(width+7, 1, 32)
        self.code_context_adapter = adapter(width, width, 32)
        self.code_asset_adapter = adapter(width, width, 32)
        # Allocation among selected assets depends on their feature differences.
        self.gap_adapter = adapter(3*width, 1, 48)
        # Each stage adjusts the query direction in the native codebook coordinates.
        self.rvq_adapter = adapter(width, ASSETS, 32)
        self.train(True)

    def train(self, mode=True):
        # Frozen base attention and feed-forward dropout must remain deterministic.
        super().train(False)
        self.training = mode
        for name, module in self.named_children():
            if name.endswith("_adapter"):
                module.train(mode)
        return self

    def context(self, market, w, previous, mem, age, slot):
        assets, c = super().context(market, w, previous, mem, age, slot)
        previous_trade = mem[...,self.width:].reshape(*mem.shape[:2], ASSETS, 3)[...,2].amax(-1) > 0
        allowed = (age >= 0) & (age < CONTEXT)
        lag = torch.where(allowed[None] & previous_trade[:,None], age[None]+1, CONTEXT+1).amin(-1)
        n = (w[...,:-1] > 1e-8).sum(-1)
        observable = torch.stack([w[...,-1], w.amax(-1), n==0, n==1, n>=2, lag/(CONTEXT+1), slot], dim=-1)
        return assets, torch.cat([c, observable], dim=-1)

    def trigger(self, e, c):
        base = self.gate(c[...,:self.width]).squeeze(-1)
        return base + 2*self.gate_adapter(c).squeeze(-1).tanh()

    def base_trigger(self, c):
        return self.gate(c[...,:self.width]).squeeze(-1)

    def _generate(self, e, context, labels=None, weights=None, force_order=False,
                  temperatures=(1.,1.,1.), capture=None):
        teacher = labels is not None and not force_order
        raw = context[...,:self.width]
        c = raw + self.code_context_adapter(raw)
        e = e + self.code_asset_adapter(e)
        count_logits = self.count(c)
        if labels is None:
            n = count_logits.argmax(-1)+1
        else:
            gold_order, n, gold_bytes = self.fields(labels)
        member_logits, allocation_logits = self.auxiliary_logits(e,c)
        initial = c + self.size(n)
        h = self.pointer_start(initial).tanh()
        pointer_keys = self.pointer_keys(e)
        used = torch.zeros_like(member_logits, dtype=torch.bool)
        rows = torch.arange(len(n),device=n.device)
        order = torch.zeros(len(n),ASSETS,dtype=torch.long,device=n.device)
        order_loss = c.new_zeros(len(n),dtype=torch.float32)
        summary = torch.zeros_like(h)
        if capture is not None:
            capture["count"].append((count_logits.float(), n-1, rows))
        for j in range(int(n.max())):
            active = n>j
            q = self.pointer_query(h+self.steps.weight[j])
            logits = ((pointer_keys*q[:,None]).sum(-1)/math.sqrt(self.width) + member_logits).float()
            logits = logits.masked_fill(used,-1.e4)
            chosen = logits.argmax(-1) if labels is None else (gold_order[:,j]-1).clamp_min(0)
            if teacher:
                order_loss = order_loss + F.cross_entropy(logits/temperatures[1],chosen,reduction="none")*active
                if capture is not None:
                    capture["order"].append((logits[active],chosen[active],rows[active]))
            order[:,j] = (chosen+1)*active
            used = used | (F.one_hot(chosen,ASSETS).bool() & active[:,None])
            item = e[rows,chosen]+self.steps.weight[j]
            h = torch.where(active[:,None],self.pointer_cell(item,h),h)
            summary = summary + self.order_read(item)*active[:,None]

        shape_h = self.order_hidden(torch.cat([h,initial+summary/n[:,None].sqrt()],dim=-1))
        ranked = e.gather(1,(order-1).clamp_min(0)[...,None].expand(-1,-1,self.width))
        positive = order>0
        selected_mean = (ranked*positive[...,None]).sum(1)/n[:,None]
        # At the final selected position there is no weaker neighbour. Its contrast is zero.
        successor = torch.roll(ranked,-1,dims=1)
        has_next = torch.arange(ASSETS,device=n.device)[None] < n[:,None]-1
        contrast = (ranked-successor)*has_next[...,None]
        gap_features = torch.cat([ranked-selected_mean[:,None],contrast,shape_h[:,None].expand_as(ranked)],dim=-1)
        base_gap = self.gap(ranked+self.steps.weight+shape_h[:,None]).squeeze(-1)
        gaps = F.softplus(base_gap + self.gap_adapter(gap_features).squeeze(-1)).float()*positive
        mass = gaps.flip([-1]).cumsum(-1).flip([-1])
        mass = mass/mass.sum(-1,keepdim=True).clamp_min(1.e-8)
        residual = torch.where(self.square_root[n,None],mass.clamp_min(1.e-12).sqrt()*positive,mass)
        shape_loss = c.new_zeros(len(n),dtype=torch.float32)
        stages = self.stages[n]
        digits = torch.zeros(len(n),8,dtype=torch.long,device=n.device)
        previous_byte = torch.zeros_like(shape_h)
        for j in range(int(stages.max())):
            active = stages>j
            bank = self.books[n,j]
            scale = self.scale[n,j].sqrt()[:,None]
            normalized = (residual/scale).clamp(-12,12)
            shape_h = self.shape_cell(previous_byte+self.shape_step.weight[j]+self.residual_embed(normalized),shape_h)
            direction = residual + scale*.5*self.rvq_adapter(shape_h).tanh()*positive
            affinity = (2*(bank*direction[:,None]).sum(-1)-bank.square().sum(-1))/self.scale[n,j,None]
            affinity = (affinity-affinity.amax(-1,keepdim=True)).clamp_min(-12.)
            logits = self.byte_output[j](shape_h).float()+self.byte_prior[n,j]+F.softplus(self.geometry[n,j,None])*affinity
            digit = gold_bytes[:,j] if teacher else logits.argmax(-1)
            if teacher:
                shape_loss = shape_loss + F.cross_entropy(logits/temperatures[2],digit,reduction="none")*active
                if capture is not None:
                    capture["shape"].append((logits[active],digit[active],rows[active]))
            digits[:,j] = digit*active
            previous_byte = self.byte_embed(256*j+digit)
            residual = residual - bank[rows,digit]

        if not teacher:
            return torch.stack([(order*self.pow12).sum(-1),(digits[:,:4]*self.pow256).sum(-1),
                                (digits[:,4:]*self.pow256).sum(-1)],dim=-1)
        terms = dict(count=F.cross_entropy(count_logits.float()/temperatures[0],n-1,reduction="none"),
                     order=order_loss,shape=shape_loss,size=n,stages=stages)
        if weights is not None:
            terms["membership"] = F.binary_cross_entropy_with_logits(member_logits.float(),(weights>0).float(),reduction="none").mean(-1)
            terms["weight"] = .5*(allocation_logits.float().softmax(-1)-weights).abs().sum(-1)
            ranked_gold = weights.gather(1,(order-1).clamp_min(0))*positive
            terms["ordered_weight"] = .5*(mass-ranked_gold).abs().sum(-1)
        return terms

    def teacher_terms(self,e,c,y,p,temperatures=(1.,1.,1.)):
        return self._generate(e,c,labels=y,weights=p,temperatures=temperatures)

    def teacher_logits(self,e,c,y):
        """Per field and active step, yield (raw logits, gold category, TRADE row index)."""
        captured = {field:[] for field in ("count","order","shape")}
        self._generate(e,c,labels=y,capture=captured)
        return captured


def build_model(warm_start=True):
    model = SeparatePortfolioHeads()
    if warm_start:
        if hashlib.sha256(START.read_bytes()).hexdigest()!=START_SHA:
            raise ValueError("Unexpected source checkpoint digest")
        state = torch.load(START, map_location="cpu", weights_only=True)["model"]
        status = model.load_state_dict(state,strict=False)
        adapters = {name for name,parameter in model.named_parameters() if parameter.requires_grad}
        if set(status.missing_keys)!=adapters or status.unexpected_keys:
            raise ValueError(f"Invalid warm start: {status}")
    return model
