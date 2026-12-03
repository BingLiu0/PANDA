"""Independent 1-day closed trajectories over the original 2,000 historical test starts."""
import json
import numpy as np
import torch
from multi_policy import HERE
from posterior_policy import PosteriorPolicy
from envs import fit
from extras import replay
from networks import decode_keys

class DayPolicy(PosteriorPolicy):
    def one(self,market,weights,hist,slot,empty=False):
        self.set_grid(np.arange(len(weights)),[slot])
        return super().one(market,weights,hist,slot,empty)

def measure(d):
    a=d['a'];key=d['k'][a];unique,inv=np.unique(key,axis=0,return_inverse=True)
    w=decode_keys(unique)[inv.reshape(-1)];sizes=(w>1e-8).sum(1)
    return dict(signals=int(a.sum()),rebalances=int(d['fills'].sum()),accounts=len(a),points=a.size,
                multi=int((sizes>=2).sum()),confirmed_5pct=int(((w>=.05).sum(1)>=2).sum()),
                counts=np.bincount(sizes,minlength=7).tolist(),mean_return=float(d['net'].mean()),mean_mdd=float(d['mdd'].mean()))
@torch.inference_mode()
def main():
    p=DayPolicy('map');tape=fit.Tape();d=fit.open_native('test',tape);ids=np.arange(len(d))
    output=replay.simulate(p,d,tape.panel,'natural',ids,np.full(len(ids),-1))
    with np.load(HERE.parent/'A/test_natural.npz') as z:
        for k in ['ids','group','day','hold']:np.testing.assert_array_equal(output[k],z[k])
        old=measure(z)
    result=dict(baseline=old,map=measure(output))
    (HERE/'day_test.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
