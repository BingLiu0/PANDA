"""Apply each deployment rule with the benchmark's shared, audited accounting."""
import json
import sys
import numpy as np
import torch
from multi_policy import MultiPolicy,HERE
from posterior_policy import PosteriorPolicy
from debias_policy import NoBiasPolicy
from envs import fit

base=HERE.parent/'A_continuous_100'
if not base.exists():base=next(HERE.parent.glob('A_100户连续回测*'))
sys.path.insert(0,str(base))
import replay_continuous as runner

def main(mode):
    dest=HERE if mode=='binary' else HERE/mode
    dest.mkdir(exist_ok=True)
    if mode in ('binary','debias'):
        factory=MultiPolicy if mode=='binary' else NoBiasPolicy
        grid=None
    else:
        factory=lambda _:PosteriorPolicy(mode)
        grid=lambda policy,step,n:policy.set_grid(np.arange(n),[step])
    with torch.inference_mode():
        runner.main(policy_factory=factory,output_dir=dest,code_dtype='i8',set_grid=grid)
    path=dest/'run.json';audit=json.loads(path.read_text());audit['arm']='A_multicomponent_50/'+mode
    audit['gate_source_sha256']=audit.pop('sha256');audit['count_checkpoint_sha256']=fit.digest(HERE/'best.pt')
    audit['size_bias_scope']='A gate only'
    path.write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'binary')
