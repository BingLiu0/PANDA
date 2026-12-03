"""Decode the calibrated conditional distribution of positive component count."""
import json
import numpy as np
import torch
from multi_policy import MultiPolicy,HERE

def uniforms(ids,steps,seed):
    # Stateless SplitMix64, one uniform for every (seed, account row, chronological step).
    i=np.asarray(ids,dtype=np.uint64).reshape(-1,1)
    t=np.asarray(steps,dtype=np.uint64).reshape(1,-1)
    with np.errstate(over='ignore'):
        z=(i+1)*np.uint64(0x9E3779B97F4A7C15)+(t+1)*np.uint64(0xD1B54A32D192ED03)+np.uint64(seed)
        z=(z^(z>>30))*np.uint64(0xBF58476D1CE4E5B9)
        z=(z^(z>>27))*np.uint64(0x94D049BB133111EB)
        z=z^(z>>31)
    return ((z>>11).astype(np.float64)+.5)/2**53

class PosteriorPolicy(MultiPolicy):
    def __init__(self,mode='sample',seed=None):
        super().__init__()
        self.mode=mode
        self.cal=json.loads((HERE/'posterior.json').read_text())
        self.seed=self.cal['seed'] if seed is None else seed
        self.ids=None

    def set_grid(self,ids,steps):
        self.ids=np.asarray(ids);self.steps=np.asarray(steps)

    def choose_count(self,x,ix,shape):
        if self.ids is None or tuple(shape)!=(len(self.ids),len(self.steps)):
            raise ValueError('Supply account and chronological step identifiers via set_grid before inference')
        margin,cond=self.count(x.half())
        op=torch.as_tensor(np.broadcast_to((self.steps%78)==0,shape).copy(),device=x.device).flatten()[ix]
        a,b=self.cal['opening'],self.cal['later']
        multi=(torch.where(op,a['slope'],b['slope'])*margin+torch.where(op,a['intercept'],b['intercept'])).sigmoid()
        cond=(cond*self.cal['conditional_inverse_temperature']).softmax(1)
        pmf=torch.cat([1-multi[:,None],multi[:,None]*cond],1)
        if self.mode=='map':
            return pmf.argmax(1)+1
        if self.mode=='mean':
            return (pmf@torch.arange(1,7,device=x.device,dtype=pmf.dtype)).round().long().clamp(1,6)
        if self.mode!='sample':raise ValueError(self.mode)
        u=torch.as_tensor(uniforms(self.ids,self.steps,self.seed),device=x.device).flatten()[ix]
        return 1+(u[:,None]>pmf.cumsum(1)[:,:-1]).sum(1)
