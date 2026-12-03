"""A bounded, conditional probability of copying a past allocation's RVQ byte."""
import torch
from torch import nn

def install(model):
    model.evidence_gate=nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,1))
    nn.init.zeros_(model.evidence_gate[-1].weight)
    nn.init.zeros_(model.evidence_gate[-1].bias)
    model.evidence_bias=nn.Parameter(torch.zeros(12,model.max_stages))

def mixture(m,j,n,source,survives,mix):
    tally=survives.sum(-1,keepdim=True).clamp_min(1)
    aggregate=(source*survives[...,None]).sum(1)/tally
    strongest=torch.where(survives,source[...,2],0.).amax(-1,keepdim=True)
    features=torch.cat([aggregate,strongest],-1)
    delta=m.evidence_gate(features).squeeze(-1)+m.evidence_bias[n,j]
    return (mix*2.*torch.sigmoid(delta)).clamp(0,.85)
