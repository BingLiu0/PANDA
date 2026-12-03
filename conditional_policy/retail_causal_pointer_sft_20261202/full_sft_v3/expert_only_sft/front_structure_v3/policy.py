"""Teacher-forced residual action and count heads for the existing autoregressive code."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "continuation_v2"
sys.path.insert(0, str(PREVIOUS / "shape"))
from load_selected import load_selected
from fit_shape import fit
sys.path.insert(0, str(PREVIOUS / "optimization"))
from run import create_model


class FrontPolicy(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.native, self.old_threshold, _ = load_selected()
        self.native.requires_grad_(False).eval()
        if arm in ("dual","guard","joint","hier"):
            file = PREVIOUS / "optimization/T/epoch_12.pt"
            if fit.digest(file) != "e75ae108dbd8439057fedf2f4b4eac379f386f8f3a1f414907c26cea95fdd21c":
                raise ValueError("unexpected source checkpoint")
            self.second = create_model("T")
            self.second.load_state_dict(torch.load(file, weights_only=True, map_location="cpu")["model"])
            self.second.requires_grad_(False).eval()
        self.residual = nn.Sequential(nn.LazyLinear(96), nn.LayerNorm(96), nn.SiLU(),
                                      nn.Dropout(.15), nn.Linear(96, 12))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @torch.no_grad()
    def inputs(self, batch):
        market, w = batch[:2]
        e, c = self.native.sequence(*batch)
        raw = c[..., :self.native.width]
        native_count = self.native.count(raw + self.native.code_context_adapter(raw))
        native_gate = self.native.trigger(e, c)
        native = torch.cat((native_gate.unsqueeze(-1), native_count.log_softmax(-1)), -1)
        raw_market = market[..., :11]
        cash = w[..., -1:]
        stocks = w[..., :-1]
        history = c[..., self.native.width+7+11:].reshape(*w.shape[:-1], 6, 20)
        age = history[..., -1]
        valid = age <= 64
        n = (history[..., :11] > 0).sum(-1)
        # Empty history has its own bucket; the cash slot counts like any other asset.
        past_n = torch.where(valid, n, 0)
        wcount = (w > 1.e-8).sum(-1).clamp(0,11)
        values = [native.clamp(-10,10), cash, stocks.sort(descending=True).values,
                  F.one_hot(wcount,12), F.one_hot(past_n[...,:3],12).flatten(-2),
                  valid.float(), age.clamp(1,65).log1p()/4.2,
                  c[...,self.native.width:self.native.width+7],
                  raw_market.mean(-2), raw_market.std(-2), raw_market.amax(-2),raw_market.amin(-2),
                  (stocks[...,None]*raw_market).sum(-2)]
        if self.arm in ("dual","guard","joint","hier"):
            partial = F.pad(raw_market, (0,market.shape[-1]-11))
            e2,c2 = self.second.sequence(partial,*batch[1:])
            raw2 = c2[...,:self.second.width]
            ng = self.second.trigger(e2,c2)
            nc = self.second.count(raw2+self.second.code_context_adapter(raw2))
            other = torch.cat([ng[...,None],nc.log_softmax(-1)],-1)
            values.append(other.clamp(-10,10))
            prior = .5*(native+other)
        else:
            prior = native
        return e,c,torch.cat(values,-1),prior

    def logits(self, x, prior):
        out = prior + self.residual(x)
        if self.arm == "hier":
            # Preserve the singleton-versus-multiple boundary learned by the native
            # model. Within the multiple group, the learned head chooses the count.
            original = x[...,1:12]
            multi = out[...,2:]
            margin = original[...,0] - original[...,1:].amax(-1)
            first = multi.amax(-1) + margin
            single = margin >= 0
            gate = torch.where(single, .70*x[...,0] + .30*out[...,0], out[...,0])
            return torch.cat((gate[...,None],first[...,None],multi),-1)
        if self.arm in ("guard","joint"):
            # Keep the original singleton decision on strong disagreement. All other
            # counts are learned. A bounded residual can still change gate decisions.
            count = out[...,1:]
            previously_single = x[...,1:12].argmax(-1)==0
            strongest_multi = count[...,1:].amax(-1)
            first = torch.where(previously_single, torch.maximum(count[...,0],strongest_multi+1.e-4),count[...,0])
            return torch.cat([out[...,:1], first[...,None], count[...,1:]],-1)
        return out

    def decode(self,e,c,logits):
        codes = self.native._generate(e.flatten(0,1),c.flatten(0,1),
                                      count_logits_override=logits[...,1:].reshape(-1,11))
        return codes.reshape(*c.shape[:2],3)

    @torch.no_grad()
    def predict_step_sequence(self, *batch):
        self.eval()
        e,c,x,prior=self.inputs(batch)
        out=self.logits(x,prior)
        return out[...,0],self.decode(e,c,out)


def load_policy(directory):
    import json
    selection=json.loads((directory/"selection.json").read_text())
    path=directory/selection["checkpoint"]
    if fit.digest(path)!=selection["sha256"]:
        raise ValueError("checkpoint hash mismatch")
    snapshot=torch.load(path,weights_only=True,map_location="cpu")
    model=FrontPolicy(snapshot["arm"]).cuda()
    model.residual.load_state_dict(snapshot["residual"])
    return model.eval(),selection["threshold"]
