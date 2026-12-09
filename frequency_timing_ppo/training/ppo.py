"""Frozen SFT proposal expansion and paired, return-aware PPO. Original parent/ledger are unchanged."""
import hashlib,json,sys
import numpy as np
import torch
from locations import RELEASE, DATA_ROOT, RUN as HERE
import rollout as fit
from _policy import Gate, ProposalModel
from ledger import Market, Split

BASE=DATA_ROOT/'frequency_sft_timing_ppo_20261208'
SOURCE=RELEASE/'training/initial_timing.pt'
DIGEST='05944a714435ab9da86262af8027a7b1f6262303f2b791b6eab87d67a7255b95'
def save(name,obj):
    p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));t.replace(p)
def initialized_gate(mode):
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Timing parent checkpoint mismatch")
    head=Gate(mode)
    head.old.load_state_dict(torch.load(SOURCE,weights_only=True,map_location='cpu')['head'])
    head.old.requires_grad_(False)
    return head

def setup():
    return Market(), ProposalModel()

def net(k):
    head=initialized_gate('learned').cuda()
    if k:head.load_state_dict(torch.load(HERE/f'epoch_{k}.pt',weights_only=True,map_location='cuda')['head'])
    return head

def collect(k,rank):
    m,b=setup();s=Split('train');dates=m.panel['dates']; ids=np.flatnonzero((dates[s.days]>='2025-06-01')&(dates[s.days+s.h-1]<='2025-10-31'))
    ids=np.random.default_rng(61209).permutation(ids); ids=np.array_split(ids,3)[k-1]; ids=np.array_split(ids,2)[rank]
    head=net(k-1).eval();rng=np.random.default_rng(91000+10*k+rank);prior=fit.init_spent(s,m,'train')
    # Original utility includes after-fee return once. Add one more copy of it.
    parts=[]
    for h,ix in fit.batches(s,ids,256):
        out=fit.rollout(s,ix,h,prior,m,b,[head],'pair',rng,return_weight=2)
        if out is not None: parts.append(out)
    assert parts
    x,old,adv=[np.concatenate(t) for t in zip(*parts)]
    np.savez_compressed(HERE/f'forks_{k}_{rank}.npz',x=x,old=old,adv=adv,accounts=ids)
    print('batch',k,rank,len(ids),len(adv),int((x[:,18]<0).sum()),flush=True)
def update(k):
    m=net(k-1)
    opt=torch.optim.AdamW(m.delta.parameters(),lr=.002)
    if k>1:opt.load_state_dict(torch.load(HERE/f'epoch_{k-1}.pt',weights_only=True)['opt'])
    data=[]
    for rank in (0,1):
        with np.load(HERE/f'forks_{k}_{rank}.npz') as z:data.append(tuple(z[n] for n in ('x','old','adv')))
    report=fit.optimize(m,opt,data,np.random.default_rng(410+k))
    x=np.concatenate([a[0] for a in data]);adv=np.concatenate([a[2] for a in data]); near=x[:,18]<0
    report.update(new_opportunities=int(near.sum()),new_win=int((near&(adv>0)).sum()),old_win=int((~near&(adv>0)).sum()))
    torch.save(dict(head=m.state_dict(),opt=opt.state_dict(),parent=DIGEST,round=k),HERE/f'epoch_{k}.pt')
    save(f'round_{k}.json',report);print(report,flush=True)
def evaluate(split,rank):
    m,b=setup();s=Split(split);prior=fit.init_spent(s,m,split)
    if split=='validation':
        cache = HERE if (HERE/'long_validation_ids.npy').is_file() else BASE
        ids=np.load(cache/'long_validation_ids.npy'); ext=[np.load(cache/'validation_market'/f,mmap_mode='r') for f in ['lookup.npy','features.npy']]
        ids=np.array_split(ids,2)[rank];schedule=[(10,x) for x in np.array_split(ids,(len(ids)+31)//32)]
    else:
        ids=np.array_split(np.arange(len(s.h)),2)[rank];ext=None;schedule=fit.batches(s,ids,128)
    rng=np.random.default_rng(302+rank);out=[];who=[]
    restricted=net(3).eval();restricted.mode='original_only'
    heads=[initialized_gate('locked').cuda().eval(),initialized_gate('wide').cuda().eval(),net(3).eval(),restricted]
    for h,ix in schedule:
        out.append(fit.rollout(s,ix,h,prior,m,b,heads,'eval',rng,ext));who.extend(ix)
    np.savez_compressed(HERE/f'{split}_{rank}.npz',rows=who,tables=np.concatenate(out,1))
def summarize(split):
    with np.load(HERE/f'{split}_0.npz') as l,np.load(HERE/f'{split}_1.npz') as r:
        ix=np.r_[l['rows'],r['rows']];assert len(np.unique(ix))==len(ix)
        arr=np.concatenate([l['tables'],r['tables']],1)[:,np.argsort(ix)]
    if (BASE/(split+'.npz')).is_file():
        with np.load(BASE/(split+'.npz')) as ref:
            assert np.array_equal(np.sort(ix),ref['rows'])
            old=ref['metrics'][-1 if split=='validation' else 1]
            np.testing.assert_allclose(arr[0,:,:10],old[:,:10],rtol=.0001,atol=.00005)
    records={n:fit.summary(a) for n,a in zip(('previous','widen_only','learned','learned_original_only'),arr)}
    for n,a in zip(records,arr):
        d=a[:,0]-arr[0,:,0];records[n].update(wins=int((d>1e-10).sum()),ties=int((np.abs(d)<=1e-10).sum()),losses=int((d< -1e-10).sum()))
    a=records['learned'];b=records['previous']
    ok=a['net']>=b['net'] and a['utility']>=b['utility'] and a['risk_violations']<=b['risk_violations'] and a['dd_excess']<=b['dd_excess'] and a['excess']<=b['excess']
    save(split+'.json',dict(results=records,passes_previous_guardrail=ok))
    print(split,records,ok,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(61209)
    task=sys.argv[1]
    if task=='collect':collect(int(sys.argv[2]),int(sys.argv[3]))
    elif task=='update':update(int(sys.argv[2]))
    elif task=='evaluate':evaluate(sys.argv[2],int(sys.argv[3]))
    elif task=='summarize':summarize(sys.argv[2])
    elif task=='export':
        state=torch.load(HERE/'epoch_3.pt',weights_only=True,map_location='cpu')
        if state['parent']!=DIGEST or state['round']!=3:
            raise ValueError("Unexpected source checkpoint")
        base_sha=hashlib.sha256((RELEASE/'sft.pt').read_bytes()).hexdigest()
        torch.save(dict(head=state['head'],epoch=3,parent_lock=base_sha,previous_timing=DIGEST),HERE/'timing.pt')
    else:raise SystemExit("Use collect, update, evaluate, summarize or export")
