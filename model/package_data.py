"""Make the versioned splits consumable by the existing portfolio dataset sample interface."""
import json
import os
from pathlib import Path
import numpy as np
from paths import HERE,DATA
from generate import CODEC
from dataset import sft_sample


def main(split):
    folder=HERE/'data'/split;original=DATA/'output/sft'/split
    z=dict(np.load(folder/'trajectories.npz'));src=np.load(original/'trajectories.npz');p=dict(np.load(DATA/'market/panel.npz'))
    ids=z['portfolio_code'];w=z['state_weights'];lib=json.loads((folder/'portfolio_codebook.json').read_text())
    book=np.zeros((len(lib),12),'i4')-1
    for i,tok in enumerate(lib):book[i,:len(tok)]=tok
    flat=ids.ravel();states=w.reshape(-1,11);tokens=np.empty((len(flat),12),'i4')
    for lo in range(0,len(flat),6000):
        ix=flat[lo:lo+6000];out=tokens[lo:lo+len(ix)];out.fill(-1)
        good=ix>=0;out[good]=book[ix[good]]
        held=states[lo:lo+len(ix)][~good].astype(float)
        if len(held):
            # Canonicalize only input arithmetic tails before encoding an observed HOLD state.
            held[held<=1e-12]=0.;held/=held.sum(1,keepdims=True)
            vals,idx=np.unique(held,axis=0,return_inverse=True)
            codes,_=CODEC.roundtrip_many([dict(weights=v,pool_size=10) for v in vals])
            packed=np.full((len(codes),12),-1,'i4')
            for i,t in enumerate(codes):packed[i,:len(t)]=t
            out[~good]=packed[idx]
    full=tokens.reshape(*ids.shape,12)
    np.savez_compressed(folder/'complete_codes.npz',tokens=full)
    obs=np.zeros_like(z['nav'][:,:-1])
    for g,(d,pool) in enumerate(zip(z['day'],z['pool'])):
        accounts=np.flatnonzero(z['group']==g)
        prev=np.vstack([p['bars'][d-1,-1,pool,3],p['bars'][d,:-1,:,3][:,pool]])
        visible=np.vstack([prev[:1],p['delayed'][d,:-1][:,pool]])
        prior_value=(w[accounts,:,:10]*(prev/visible)[None]).sum(2)+w[accounts,:,-1]
        obs[accounts]=z['nav'][accounts,:-1]/prior_value
    z['observed_nav']=obs.astype('f4');z['loss_mask']=np.ones(ids.shape,bool)
    z['metrics']=src['metrics'].copy();z['metrics'][:,6]=z['nav'][:,-1]-1
    z['metrics'][:,7]=z['metrics'][:,6]-z['metrics'][:,0]
    z['reference_legs']=src['reference_legs'];z['horizon']=src['horizon']
    out=folder/'packaged.npz';np.savez_compressed(out,**z);os.replace(out,folder/'trajectories.npz')
    import shutil
    shutil.copyfile(original/'accounts.jsonl',folder/'accounts.jsonl')
    sample=sft_sample(p,dict(**z,complete_codes=full),0,1,4)
    assert sample['target_portfolio'].shape==(4,12) and np.isfinite(sample['market_5m']).all()
    assert np.all((ids>=0)==z['action']) and np.allclose(w.sum(2),1.,atol=2e-6)
    print('verified',split,len(w),int(z['action'].sum()),flush=True)
if __name__=='__main__':
    for name in ('train','validation','test'):main(name)
