"""Matched hard-label training control that sees the market and the actual ledger, with START history at every slot."""
from contextlib import ExitStack
from unittest.mock import patch
from envs import *
@torch.inference_mode()
def capture_empty(front,b):
    mk,w,a,k,y=b;size,steps=a.shape
    mk=mk.flatten(0,1)[:,None];w=w.flatten(0,1)[:,None]
    a=a.reshape(-1,1);k=k.reshape(-1,1,3);y=y.reshape(-1,1,11)
    tm=torch.arange(steps,device=w.device).repeat(size)[:,None]/78
    zp=torch.zeros_like(w);age=torch.zeros((1,1),device=w.device,dtype=torch.long)
    with ExitStack() as scope:
        for net,mi in ((front.native,mk),(front.second,torch.nn.functional.pad(mk[...,:11],(0,mk.shape[-1]-11)))):
            mem=net.token(torch.full_like(a,2),torch.zeros_like(k),zp)
            ctx=net.context(mi,w,zp,mem,age,tm)
            scope.enter_context(patch.object(net,'sequence',return_value=ctx))
        out=capture(front,(mk,w,a,k,y))
    return {s:v.reshape(size,steps,*v.shape[2:]) for s,v in out.items()}

def main():
    torch.set_num_threads(1);front,_=load_policy(FRONT/'joint');tape=fit.Tape()
    for split in ['forward','train','pretrain','validation','test']:
        path=ROOT/'data'/f'empty_{split}.pt'
        if path.is_file():continue
        parts={}
        def add(b):
            for key,v in capture_empty(front,b).items():
                if key in ('asset','glob','native','count','order','byte'):parts.setdefault(key,[]).append((v.half() if key in ('asset','glob') else v).cpu())
        if split=='forward':
            d=np.load(ROOT/'data/forward/index.npy');mk=torch.from_numpy(np.load(ROOT/'data/forward_features/pretrain/market_features.npy')).cuda()
            days=[]
            for i,g in enumerate(d):
                with np.load(ROOT/'data/forward'/f'{g:04d}.npz') as z:
                    w,a,k,y=[torch.from_numpy(z[s]).cuda() for s in ('w','a','key','target')];days.extend([int(z['day'])]*len(w))
                add((mk[i:i+1].expand(len(w),-1,-1,-1),w,a.long(),k,y))
        else:
            ds=fit.open_native(split,tape if split!='pretrain' else None);days=ds.account_days
            for ix in torch.arange(len(ds),device='cuda').split(16):add(ds.batch(ix))
            del ds
        result={k:torch.cat(v) for k,v in parts.items()};result['days']=torch.tensor(days)
        fit.save(path,result);print(split,result['count'].shape,flush=True)
if __name__=='__main__':main()
