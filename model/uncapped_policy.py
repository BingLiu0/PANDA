"""PPO adapter for the frozen new_hybrid proposal models. Cash is canonical position ten."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
# Historical PPO checkpoints require their original frozen proposal distribution.
import os
import sys
from pathlib import Path
import paths

base = Path(os.environ.get("PANDA_PPO_BASE_ROOT", paths.PROJECT.parent / "PANDA-ppo-reproduction"))
if not (base / "model/fast_hybrid.py").is_file():
    raise RuntimeError("Historical PPO requires its matching SFT base. See docs/training.md, 历史 PPO 实验.")
sys.path.append(str(base / "model"))
if "PANDA_SFT_CHECKPOINTS" not in os.environ:
    paths.CHECKPOINTS = base / "checkpoints"
from fast_hybrid import LiveHybrid
from networks import blob, decode_keys, tensor

PREF_DIM = 9
OBS_DIM = 133 + PREF_DIM


class Candidates(LiveHybrid):
    def __init__(self):
        super().__init__('new')
        self.singletons = tensor(np.column_stack([np.arange(1,12),np.zeros((11,2),dtype=np.int64)]))
        self.eye = torch.eye(11,device='cuda')

    @torch.no_grad()
    def options(self,x,memory,memw):
        unknown,inv=np.unique(blob(memory),return_inverse=True)
        pos=self.sorted.searchsorted(unknown).clip(0,len(self.sorted)-1)
        known=self.sorted[pos]==unknown
        extra=np.union1d(unknown[~known],np.zeros(1,dtype='V24'))
        mapped=np.where(known,self.order[pos],len(self.vocab)+np.searchsorted(extra,unknown))
        keys=np.concatenate([self.keys,extra.view('i8').reshape(-1,3)])
        empty=len(self.vocab)+int(np.searchsorted(extra,np.zeros(1,dtype='V24')[0]))
        g,c,s,valid=self.ranked(tensor(x),tensor(mapped[inv].reshape(memory.shape[:2])),
                               tensor(memw.astype('f4')),empty,tensor(keys),return_options=True)
        # Add every fully invested stock and cash, below the frozen SFT winner.
        b=len(x);floor=s.masked_fill(~valid,-1e8).amax(1,keepdim=True)-5
        scores=torch.cat([s,floor.expand(-1,11)],1)
        codes=torch.cat([c,self.singletons[None].expand(b,-1,-1)],1)
        valid=torch.cat([valid,torch.ones((b,11),device='cuda',dtype=torch.bool)],1)
        equal=(codes[:,:,None,:]==codes[:,None,:,:]).all(-1)
        # Merge equal complete portfolios, keeping the largest prior score, then the first tie.
        col=torch.arange(17,device='cuda')
        dominates=(scores[:,None,:]>scores[:,:,None])|((scores[:,None,:]==scores[:,:,None])&(col[None,:]<col[:,None]))
        keep=valid&~(equal&valid[:,None,:]&dominates).any(2)
        unique,inverse=np.unique(c.cpu().numpy().reshape(-1,3),axis=0,return_inverse=True)
        weights=tensor(decode_keys(unique)[inverse].reshape(b,6,11))
        weights=torch.cat([weights,self.eye[None].expand(b,-1,-1)],1)
        return (g-self.threshold)*6,scores.masked_fill(~keep,-1e5),codes,weights


class Policy(nn.Module):
    """Train only the gate correction, proposal re-ranking and value estimate."""
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(OBS_DIM,128),nn.LayerNorm(128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.gate=nn.Linear(64,1)
        self.value=nn.Linear(64,1)
        self.rank=nn.Sequential(nn.Linear(64+11+3,64),nn.Tanh(),nn.Linear(64,1))
        for layer in (self.gate,self.rank[-1],self.value):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,obs,weights,base_gate,base_scores):
        ctx=self.context(obs);current=torch.cat([obs[:,:120].reshape(-1,10,12)[:,:,0],obs[:,121:122]],1)
        turnover=(weights[:,:,:10]-current[:,None,:10]).abs().sum(2)
        nlegs=((weights[:,:,:10]-current[:,None,:10]).abs()>1e-6).sum(2)/10
        structural=torch.stack([turnover,nlegs,base_scores.clamp(-30,0)/10],2)
        adjust=self.rank(torch.cat([ctx[:,None].expand(-1,weights.shape[1],-1),weights,structural],2)).squeeze(2)
        gate=base_gate+self.gate(ctx).squeeze(1)
        conditional=(base_scores+adjust).log_softmax(1)
        logp=torch.cat([F.logsigmoid(-gate)[:,None],F.logsigmoid(gate)[:,None]+conditional],1)
        return logp,self.value(ctx).squeeze(1),gate
