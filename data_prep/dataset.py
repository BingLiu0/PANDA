"""Read the shared panel, execute a self-financing target and expose portfolio windows."""
from pathlib import Path
import json
import numpy as np
import os
ROOT = Path(os.environ.get("PANDA_DATA_ROOT", Path(__file__).resolve().parents[1] / "workspace")).resolve()
FEE=.0005

def post_fee(before,target):
    """before and target are arrays ending in [ten stock weights, cash]."""
    fraction=np.ones(before.shape[:-1])
    for _ in range(5):
        fraction=1-FEE*np.abs(fraction[...,None]*target[...,:-1]-before[...,:-1]).sum(-1)
    return fraction

def reward(ret,hold_ret,mdd,budget,filled_legs,allowed_legs):
    """Terminal utility, decimal NAV units. Partial rewards may use differences."""
    return ret-hold_ret-np.maximum(mdd-budget,0.)-.001*np.maximum(filled_legs-allowed_legs,0)

def quota(annual,elapsed_sessions,phase):
    return np.floor(phase+annual*elapsed_sessions/252).astype(int)

def market_window(panel,day,slot,pool):
    prev=panel['lengths'][day-1]
    bars=np.concatenate((panel['bars'][day-1,:prev][:,pool],panel['bars'][day,:max(0,slot-1)][:,pool]))
    return bars[-32:].transpose(1,0,2)

def load_stage(stage,split):
    p=ROOT/'output'/stage/split
    profiles=[json.loads(x) for x in (p/'accounts.jsonl').read_text().splitlines()]
    arrays=dict(np.load(p/'trajectories.npz',allow_pickle=False))
    if stage=='sft':arrays['complete_codes']=np.load(p/'complete_codes.npz')['tokens']
    return profiles,arrays

def sft_sample(panel,arrays,i,start,length):
    end=min(start+length,78)
    if not 0<=start<end: raise ValueError('empty window')
    group=arrays['group'][i]; pool=arrays['pool'][group]; day=arrays['day'][group]
    return dict(market_5m=np.stack([market_window(panel,day,t,pool) for t in range(start,end)]),
                current_weights=arrays['state_weights'][i,start:end],nav=arrays['observed_nav'][i,start:end],
                history_start=max(0,start-64),history=arrays['action'][i,max(0,start-64):start],
                history_portfolio=arrays['complete_codes'][i,max(0,start-64):start],
                target_portfolio=arrays['complete_codes'][i,start:end],
                action=arrays['action'][i,start:end],loss_mask=arrays['loss_mask'][i,start:end],
                pool=pool)
