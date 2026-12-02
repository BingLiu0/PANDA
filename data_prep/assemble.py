"""Build the training curriculum from complete matched groups. Inputs are restricted to train/."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from dataset import ROOT

def read_trial(root, stage):
    p = root / stage / 'train'
    with np.load(p / 'trajectories.npz', allow_pickle=False) as source:
        data = dict(source)
    profiles = [json.loads(s) for s in (p / 'accounts.jsonl').read_text().splitlines()]
    codes = json.loads((p / 'portfolio_codebook.json').read_text()) if stage == 'sft' else []
    return data, profiles, codes

def assemble(stage, old, work):
    trials = [read_trial(root, stage) for root in [old / 'output', *(work / str(i) for i in range(1, 5))]]
    base, profiles, _ = trials[0]
    out = {key: val.copy() for key, val in base.items()}
    dest = ROOT / 'output' / stage / 'train'
    for data, people, _ in trials[1:]:
        for key in ('day', 'group', 'horizon'):
            assert np.array_equal(base[key], data[key])
        for old_p, new_p in zip(profiles, people, strict=True):
            assert all(old_p[k] == new_p[k] for k in old_p if k not in ('pool', 'initial_weights'))
        assert np.array_equal((data['initial'][:, :-1] > 0).sum(1), (base['initial'][:, :-1] > 0).sum(1))
    # Select whole groups; keep a preassigned natural subset at every horizon.
    rng = np.random.default_rng(20261201)
    eligible = np.zeros(len(out['day']), bool)
    for horizon in np.unique(out['horizon']):
        groups = np.flatnonzero(out['horizon'] == horizon)
        eligible[rng.choice(groups, round(0.60 * len(groups)), replace=False)] = True
    selected = np.zeros(len(eligible), int)
    rows = []
    for g in range(len(selected)):
        accounts = base['group'] == g
        metrics = np.stack([d['metrics'][accounts].mean(0) for d, _, _ in trials])
        net = metrics[:, 6 if stage == 'sft' else 1]
        excess = net - metrics[:, 0]
        valid = (net >= net[0]) & (excess >= excess[0])
        if stage == 'rl':
            valid &= metrics[:, 5] >= metrics[0, 5]
        trial = int(np.argmax(np.where(valid, net, -np.inf))) if eligible[g] else 0
        selected[g] = trial
        rows.append([g, profiles[np.flatnonzero(accounts)[0]]['start'], int(out['horizon'][g]),int(accounts.sum()),
                     int(eligible[g]), trial, net[0], net[trial], excess[0], excess[trial]])
    chosen = selected[base['group']]
    people_out = list(profiles)
    events = []
    new_codes, code_index = [], {}
    for trial, (data, people, codes) in enumerate(trials):
        acc = chosen == trial
        for i in np.flatnonzero(acc):
            people_out[i] = people[i]
        out['pool'][selected == trial] = data['pool'][selected == trial]
        for key in ('initial','metrics',*(('action','state_weights','observed_nav','nav') if stage=='sft' else ())):
            out[key][acc] = data[key][acc]
        ev = data['reference_legs']
        events.append(ev[acc[ev[:,0].astype(int)]])
        if stage == 'sft':
            refs = data['portfolio_code'][acc].copy()
            table = np.full(len(codes), -1, dtype=int)
            for idx in np.unique(refs[refs >= 0]):
                token = tuple(codes[int(idx)])
                if token not in code_index:
                    code_index[token] = len(new_codes)
                    new_codes.append(token)
                table[idx] = code_index[token]
            traded = refs >= 0
            refs[traded] = table[refs[traded]]
            out['portfolio_code'][acc] = refs
    filled = np.concatenate(events)
    out['reference_legs'] = filled[np.lexsort((filled[:,0], filled[:,1], out['group'][filled[:,0].astype(int)]))]
    if stage == 'sft':
        action = out['action']
        mask = np.ones_like(action, bool)
        for times in (np.arange(78)==0, np.arange(78)>0):
            negatives = np.flatnonzero(times & (action == 0))
            keep = np.count_nonzero(times & (action == 1))
            if keep < len(negatives):
                mask.flat[rng.choice(negatives, len(negatives)-keep, replace=False)] = False
        out['loss_mask'] = mask
        (dest/'portfolio_codebook.json').write_text(json.dumps(new_codes))
    np.savez_compressed(dest / 'trajectories.npz', **out)
    (dest / 'accounts.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in people_out))
    with (dest/'curriculum_groups.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['group','start','sessions','accounts','eligible','selected_trial','old_net','new_net','old_excess','new_excess'])
        w.writerows(rows)
    print(stage, 'accounts by selected trial',np.bincount(chosen,minlength=5),flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('baseline', type=Path)
    p.add_argument('work', type=Path)
    args = p.parse_args()
    for stage in ('sft', 'rl'):
        assemble(stage, args.baseline, args.work)
