"""One row per account trajectory in fixed pool coordinates, with a strictly shifted portfolio history."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from paths import DATA, ROOT
from prepare import market_day,token_key
from networks import decode_keys,tensor
from generate import CODEC

def read_market():
    with np.load(DATA/'market/panel.npz') as f:return {k:f[k] for k in ('bars','delayed','fill','at_open','dates','symbols')}

class Tape:
    def __init__(self):
        self.panel=read_market()
        cache=ROOT.parent/'cache'
        self.ids=np.array([int(r['global_tokenizer_index']) for r in csv.DictReader((DATA/'market/symbols.csv').open())])
        self.lookup=np.load(cache/'lookup.npy',mmap_mode='r')
        rng=np.random.default_rng(7821)
        # Data-independent fixed projection of the official frozen 32-bar Kronos features.
        self.projection=tensor(rng.normal(0,1/np.sqrt(1664),(1664,48)).astype('f4'))
        self.parts=[]
        for i in range(2):
            f=np.load(cache/f'part{i}.npy',mmap_mode='r')
            self.parts.append(torch.cat([tensor(np.array(f[j:j+8192])).float()@self.projection for j in range(0,len(f),8192)]))

    def features(self,days,pools):
        t=days[:,None]*78+np.maximum(-1,np.arange(78)-2)
        idx=self.lookup[t[:,:,None],self.ids[pools][:,None,:]]
        if np.any(idx<0):raise ValueError('Missing frozen causal window')
        ii=tensor(idx.astype('i8'))
        z=torch.empty((*ii.shape,48),device=ii.device)
        for i,bank in enumerate(self.parts):
            which=ii%2==i;z[which]=bank[ii[which]//2]
        raw=tensor(np.stack([market_day(self.panel,d,p) for d,p in zip(days,pools)]).astype('f4'))
        return torch.cat([torch.asinh(raw),torch.nn.functional.layer_norm(z,(48,))],3)

class Trajectories:
    def __init__(self,split,tape,*,folder=None):
        folder=Path(folder) if folder is not None else HERE.parent/'data'/split
        with np.load(folder/'trajectories.npz') as f:
            self.days=f['day'];self.pools=f['pool'];self.groups=f['group'];self.initial=f['initial']
            self.w=tensor(f['state_weights']);self.a=tensor(f['action'].astype('i8'))
            ids=f['portfolio_code'];self.expert_nav=f['nav']
        lookup=np.array([token_key(row) for row in json.loads((folder/'portfolio_codebook.json').read_text())]+[[0,0,0]],'i8')
        assert np.array_equal(ids>=0,self.a.cpu().numpy().astype(bool))
        self.y=tensor(lookup[ids]);tw=tensor(decode_keys(lookup)[ids])
        self.market=tape.features(self.days,self.pools)
        self.group=tensor(self.groups);self.account_days=self.days[self.groups]
        p=tape.panel;ratios=[]
        for d,pool in zip(self.days,self.pools):
            prev=np.vstack([p['bars'][d-1,-1,pool,3],p['delayed'][d,:77][:,pool]])
            ratios.append(np.column_stack([p['fill'][d][:,pool]/prev,np.ones(78)]))
        pre=self.w*tensor(np.stack(ratios).astype('f4'))[self.group]
        pre=pre/pre.sum(-1,keepdim=True)
        self.target=torch.where(self.a.bool()[:,:,None],tw,pre)
        assert torch.allclose(self.target.sum(2),torch.ones_like(self.a,dtype=torch.float32),atol=2e-6)

    def __len__(self):return len(self.groups)

    def batch(self,i):
        return self.market[self.group[i]],self.w[i],self.a[i],self.y[i],self.target[i]
