"""Shared portfolio classification and history-copy head."""
import torch
from torch import nn
from torch.nn import functional as F

class Head(nn.Module):
    def __init__(self,d,k,mode):
        super().__init__();self.k=k;self.mode=mode
        self.emb=nn.Embedding(k+1,24)
        self.stem=nn.Sequential(nn.Linear(d+8*24,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.2),nn.Linear(256,192),nn.LayerNorm(192),nn.SiLU())
        self.temporal=nn.ModuleList([nn.Conv1d(192,192,3,dilation=q) for q in [1,2,4,8]]) if mode=='temporal' else nn.ModuleList()
        self.drop=nn.Dropout(.15);self.out=nn.Linear(192,k+1+8)
    def forward(self,x,m,empty):
        h=self.stem(torch.cat([x,self.emb(m.clamp_max(self.k).long()).flatten(-2)],-1))
        for j,layer in enumerate(self.temporal):
            a=F.pad(h.transpose(1,2),(2*(2**j),0))
            h=h+self.drop(F.silu(layer(a).transpose(1,2)))
        raw=self.out(self.drop(h))
        return torch.cat([raw[...,:self.k+1],raw[...,self.k+1:].masked_fill(m==empty,-1e8)],-1)
