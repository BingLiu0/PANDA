"""Materialize complete Portfolio tokens for trade and hold, including prior history."""
from generate import CODEC,ROOT
import json,numpy as np
def build(split):
    p=ROOT/'output/sft'/split
    a=np.load(p/'trajectories.npz');library=json.loads((p/'portfolio_codebook.json').read_text())
    states=a['state_weights'];refs=a['portfolio_code'];N=refs.size
    packed=np.full((N,12),-1,np.int32)
    for start in range(0,N,4096):
        stop=min(start+4096,N);sub=refs.ravel()[start:stop];batch=states.reshape(-1,11)[start:stop]
        rows=np.flatnonzero(sub<0)
        if len(rows):
            vectors=batch[rows].astype(float);vectors/=vectors.sum(1,keepdims=True)
            unique,inv=np.unique(vectors,axis=0,return_inverse=True)
            ts,_=CODEC.roundtrip_many([dict(weights=v,pool_size=10) for v in unique])
            for j,k in enumerate(rows):
                token=ts[inv[j]];packed[start+k,:len(token)]=token
        for k in np.flatnonzero(sub>=0):
            token=library[sub[k]];packed[start+k,:len(token)]=token
    np.savez_compressed(p/'complete_codes.npz',tokens=packed.reshape((*refs.shape,12)))
    print(split,N,flush=True)
if __name__=='__main__':
    for split in ['train','validation','test']: build(split)
