"""Offline, one-rebalance demonstrations for the training partition only."""
import csv
import json
import numpy as np
from dataset import ROOT, load_stage, post_fee, quota, reward
from generate import CODEC
from environment import PortfolioEnv

def build():
    profiles, data = load_stage('rl', 'train')
    panel = dict(np.load(ROOT/'market/panel.npz'))
    directory = ROOT/'output/rl/train'
    candidates = [np.eye(11)[-1]]
    for i in range(10):
        w = np.zeros(11)
        w[[i, 10]] = [.45, .55]
        candidates.append(w)
        for j in range(i):
            w = np.zeros(11)
            w[[i,j,10]] = [.45,.45,.10]
            candidates.append(w)
    for i in range(10):
        for exposure in (.75, 1.0):
            w = np.zeros(11)
            w[[i,10]] = [exposure, 1-exposure]
            candidates.append(w)
        for j in range(10):
            if i != j:
                w = np.zeros(11)
                w[[i,j]] = [.7,.3]
                candidates.append(w)
    tokens, targets = CODEC.roundtrip_many([dict(weights=w,pool_size=10) for w in candidates])
    targets = np.stack(targets)
    assert np.isfinite(targets).all() and np.all(targets >= 0) and np.allclose(targets.sum(1),1)
    assert (targets[:,:10].max(1)==1).sum()==10
    tokens = [[int(x) for x in token] for token in tokens]
    filename = directory/'offline_demonstrations.csv'
    solution = {}
    pending = filename.with_suffix('.pending.csv')
    with pending.open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['account','entry_step','token_json','net_return','hold_return','max_drawdown','filled_legs','allowed_legs','reward'])
        for g,(day,pool,h) in enumerate(zip(data['day'],data['pool'],data['horizon'])):
            ids = np.flatnonzero(data['group'] == g)
            fills = panel['fill'][day:day+h][:,:,pool].reshape(-1,10).astype(float)
            closes = panel['bars'][day:day+h][:,:,pool,3].reshape(-1,10).astype(float)
            start = panel['bars'][day-1,-1,pool,3].astype(float)
            path = np.stack([fills, closes], axis=1).reshape(-1,10)
            stocks = data['initial'][ids,:10] / start
            cash = data['initial'][ids,10]
            nav = np.column_stack([np.ones(len(ids)),stocks @ path.T + cash[:,None]])
            prefix_peak = np.maximum.accumulate(nav,axis=1)
            prefix_dd = np.maximum.accumulate(1 - nav / prefix_peak,axis=1)
            hold = nav[:,-1]-1
            assert np.allclose(hold,data['metrics'][ids,0],rtol=0,atol=1e-9)
            risk = np.array([profiles[i]['max_drawdown'] for i in ids])
            annual = np.array([profiles[i]['annual_leg_budget'] for i in ids])
            phase = np.array([profiles[i]['frequency_phase'] for i in ids])
            allowance = quota(annual,h,phase)
            mdd = prefix_dd[:,-1].copy()
            best = reward(hold,hold,mdd,risk,0,allowance)
            ret = hold.copy()
            legs = np.zeros(len(ids),int)
            entry = np.full(len(ids),-1)
            tok_idx = np.full(len(ids),-1)
            for t in range(0,78*h,13):
                permitted = quota(annual,(t+1)/78,phase)
                nav_index = 2*t+1
                fill_nav = nav[:,nav_index]
                before = np.column_stack([stocks*fills[t],cash])/fill_nav[:,None]
                gross = targets[:,:10] @ (path[2*t+1:]/fills[t]).T + targets[:,10,None]
                # Drawdown across the join is the worse of pre-trade, internal post-trade,
                # and the drop from the pre-trade peak to the lowest later NAV.
                internal_dd = (1-gross/np.maximum.accumulate(gross,axis=1)).max(1)
                retain = post_fee(before[:,None,:],targets)
                num = (abs(retain[:,:,None]*targets[None,:,:10]-before[:,None,:10])>1e-8).sum(-1)
                scale = fill_nav[:,None]*retain
                dd = np.maximum(np.maximum(prefix_dd[:,nav_index,None],internal_dd),
                                1-scale*gross.min(1)/prefix_peak[:,nav_index,None])
                result = scale*gross[:,-1]-1
                value = reward(result,hold[:,None],dd,risk[:,None],num,allowance[:,None])
                valid = (num>0)&(num<=permitted[:,None])&(dd<=risk[:,None])&(result>hold[:,None])
                values = np.where(valid,value,-np.inf)
                ix = np.arange(len(ids))
                j = values.argmax(1)
                win = values[ix,j] > best + 1e-10
                k = ix[win]; z = j[win]
                best[k]=value[k,z];mdd[k]=dd[k,z];ret[k]=result[k,z];legs[k]=num[k,z];entry[k]=t;tok_idx[k]=z
            for k,i in enumerate(ids):
                token = None if entry[k]<0 else tokens[tok_idx[k]]
                writer.writerow([profiles[i]['id'],entry[k],json.dumps(token),ret[k],hold[k],mdd[k],legs[k],allowance[k],best[k]])
                if token is not None and (int(h),int(entry[k])>0) not in solution:
                    solution[int(h),int(entry[k])>0] = (i,entry[k],token,ret[k],mdd[k],legs[k],best[k])
    for i,t,token,ret,dd,legs,value in solution.values():
        env = PortfolioEnv(panel,profiles,data,i,CODEC)
        for j in range(78*env.horizon):
            _, final, _, info = env.step(token if j==t else None)
        assert np.allclose([ret,dd,legs,value],[info['net_return'],info['mdd'],info['legs'],final],rtol=0,atol=1e-9)
    pending.replace(filename)
    print('Verified representative TRADE replays:',len(solution),flush=True)

if __name__=='__main__':
    build()
