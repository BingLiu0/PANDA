"""Rebuild the ten-session validation feature cache from private bars and pinned Kronos weights."""
import json, os, time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
import torch.nn.functional as F
from locations import RUN as out, DATA_ROOT as project
from prepare_kronos import digest, prepare
from bars import MarketEncoder

prepare(check_only=True)
torch.set_num_threads(1)
torch.set_float32_matmul_precision("highest")
encoder = MarketEncoder()
kr, tok = encoder.kronos, encoder.tokenizer
data = project/'retail_sim_sft_rl_return_20261201'
with np.load(data/'market/panel.npz') as panel:
    bars=panel['bars'];opening=panel['opening'];symbols=panel['symbols']
bars=bars.reshape(-1,len(symbols),6)
need=np.zeros(bars.shape[:2],bool)
splits={}
def indices(d):return 78*d+np.maximum(-1,np.arange(78)-2)
# Validation accounts in Nov--Dec only. Each gets a full, chronological 10-session path.
dates=np.load(data/'market/panel.npz')['dates']
with np.load(data/'output/rl/validation/trajectories.npz') as z:
    day=z['day'][z['group']]; pool=z['pool'][z['group']]
ids=np.flatnonzero((dates[day]>='2025-11-01') & (dates[day+9]<='2025-12-31'))
clean=(np.isfinite(bars).all(-1)&(bars[:,:,:4]>0).all(-1)).reshape(-1,78,len(symbols)).all(1)
ids=np.array([i for i in ids if clean[day[i]-1:day[i]+10,pool[i]].all()])
with np.load(data/'market/panel.npz') as pf:
    fills=pf['fill'];delayed=pf['delayed'][:,:77]
    execution_ok=(np.isfinite(fills)&(fills>0)).all(1)&(np.isfinite(delayed)&(delayed>0)).all(1)
    volume_ok=(pf['bars'][:,:,:,4]>0).all(1)
ids=np.array([i for i in ids if execution_ok[day[i]:day[i]+10,pool[i]].all() and volume_ok[day[i]-1:day[i]+10,pool[i]].all()])
assert len(ids)>0
ids=np.sort(np.random.default_rng(8501).choice(ids,min(256,len(ids)),replace=False))
np.save(out/'long_validation_ids.npy',ids)
for i in ids:
    for d in range(day[i],day[i]+10):
        need[np.ix_(indices(d), pool[i])]=True
t,s=np.where(need);old_cache=project/'rl_readiness_latest_sft_20261203/rl_market'
rl_lookup=np.load(old_cache/'lookup.npy',mmap_mode='r');rl_bank=np.load(old_cache/'features.npy',mmap_mode='r')
oldidx=rl_lookup[t,s]
lookup=np.full(need.shape,-1,np.int32);lookup[t,s]=np.arange(len(s))
calendar=[datetime.fromtimestamp(int(v),ZoneInfo("America/New_York")) for v in (opening[:,None]+300*np.arange(78)).ravel()]
calendar=np.array([(x.minute,x.hour,x.weekday(),x.day,x.month) for x in calendar])
projector=torch.as_tensor(np.random.default_rng(7821).normal(0,1/np.sqrt(1664),(1664,48)).astype('f4'),device='cuda')
def project(x):return F.layer_norm(x.float()@projector,(48,)).cpu().numpy()
@torch.inference_mode()
def fresh(ix):
    rows=t[ix,None]+np.arange(-31,1)
    raw=bars[rows,s[ix,None]].astype('f8')
    assert np.isfinite(raw).all() and (raw[:,:,:4]>0).all()
    x=np.clip((raw-raw.mean(1,keepdims=True))/(raw.std(1,keepdims=True)+1e-5),-5,5).astype('f4')
    l,r=tok.encode(torch.as_tensor(x,device='cuda'),half=True)
    _,v=kr.decode_s1(l,r,torch.as_tensor(calendar[rows],device='cuda'))
    v=v.half().float()
    return project(torch.cat([v.mean(1),v[:,-1]],1).half())
dest=out/'validation_market';dest.mkdir(exist_ok=True)
bank=np.lib.format.open_memmap(dest/'features.pending.npy','w+',np.float32,(len(t),48))
ix=np.flatnonzero(oldidx>=0)
for j in range(0,len(ix),4096):
    sel=ix[j:j+4096];bank[sel]=rl_bank[oldidx[sel]]
ix=np.flatnonzero(oldidx>=0);probe=np.random.default_rng(634).choice(ix,128,replace=False)
a=fresh(probe);b=bank[probe];diff=abs(a-b)
cos=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
assert np.isfinite(diff).all() and cos.min()>.995,(diff.max(),cos.min())
missing=np.flatnonzero(oldidx<0)
print('Required',len(t),'compute',len(missing),'cosine',cos.min(),flush=True)
start=time.monotonic()
for j in range(0,len(missing),192):
    ix=missing[j:j+192];bank[ix]=fresh(ix)
    if j%(192*100)==0:print(j,len(missing),round(time.monotonic()-start,1),flush=True)
assert np.isfinite(bank).all() and (np.std(bank,axis=1)>.9).all()
bank.flush();del bank
os.replace(dest/'features.pending.npy',dest/'features.npy');np.save(dest/'lookup.npy',lookup)
info=dict(unique=len(t),reused=int((oldidx>=0).sum()),generated=len(missing),splits=splits,check_size=len(probe),
          max_abs_diff=float(diff.max()),mean_abs_diff=float(diff.mean()),min_cos=float(cos.min()),symbol_order=symbols.tolist(),
          sha256={f:digest(dest/f) for f in ['features.npy','lookup.npy']})
(dest/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
print(json.dumps(info,ensure_ascii=False),flush=True)
