"""Fixed 50-epoch training and date-disjoint calibration of two business targets."""
import argparse,math,time
import numpy as np
import torch
from common import ROOT,FRONT,fit,load_policy,read,validation_dates
from specialist import SimpleHead
from torch.nn import functional as F

from protocol import EPOCHS,UPDATES,ACTION_TARGET,SIMPLE_TARGET,grade

SEED=20261203
def cache(split):
    source=torch.load(ROOT/f"{split}.cache.pt",map_location="cpu",weights_only=True)
    days=source.pop("days").numpy()
    return {k:v.cuda() for k,v in source.items()},days

def rows(data,idx):
    return {k:v[idx].flatten(0,1) for k,v in data.items()}

def build(data,arm):
    from networks import decode_keys
    keys=np.column_stack([np.full(256,25),np.arange(256),np.zeros(256,int)])
    w=decode_keys(keys)
    from generate import CODEC
    from prepare import token_key
    tok,_=CODEC.roundtrip_many([dict(weights=v.astype('f8')/v.astype('f8').sum(),pool_size=10) for v in w])
    canonical=np.array([token_key(t) for t in tok])
    stable=np.all(canonical==keys,axis=1)
    # Every supervised gold byte must be available, including a codec edge case
    # whose decoded weights round-trip to a neighbouring byte.
    if arm in ("traces","trajectory"):
        from memory import TraceHead
        from trajectory_weight import TrajectoryWeight
        cls=TraceHead if arm=="traces" else TrajectoryWeight
        model=cls(data['glob'].shape[-1],data['asset'].shape[-1],torch.tensor(w[:,0])).cuda()
        src=read(ROOT/"anchored"/"selection.json")
        ck=torch.load(ROOT/"anchored"/src["checkpoint"],weights_only=True,map_location="cpu")
        invalid=model.load_state_dict(ck["model"],strict=False)
        assert not invalid.unexpected_keys and all(k.startswith(("trust.","trace_weight.","velocity.","blend.")) for k in invalid.missing_keys)
    elif arm=="constrained":
        from constrained import ConstraintHead
        model=ConstraintHead(data["glob"].shape[-1],data["asset"].shape[-1],torch.tensor(w[:,0])).cuda()
    else:
        model=SimpleHead(data['glob'].shape[-1],data['asset'].shape[-1],torch.tensor(w[:,0]),arm).cuda()
    model.stable_code.copy_(torch.tensor(stable,device="cuda") | (data['byte'][data['count']==2].long().bincount(minlength=256)>0))
    return model

@torch.no_grad()
def outputs(m,data,oracle=False):
    m.eval();out=[];check=[]
    for ix in torch.arange(len(data['action']),device="cuda").split(48):
        r=rows(data,ix)
        vs=m.generate(r)
        out.append(torch.cat([vs[0][:,None],vs[1],torch.stack(vs[2:],1)],1).cpu().numpy())
        if oracle:
            mat=torch.zeros(len(r['count']),4,dtype=torch.bool,device="cuda")
            g,sz,ctx,h=m.encode(r)
            n=r['count'].long();simple=(n==1)|(n==2);pair=n==2
            p=r['order'].long()-1
            mat[simple,0]=(m.pointers(h[simple]).gather(-1,(n[simple]-1)[:,None,None].expand(-1,11,1)).squeeze(-1).argmax(-1)==p[simple,0])
            if pair.any():
                sub={k:v[pair] for k,v in r.items()};one,two=p[pair,0],p[pair,1]
                mat[pair,1]=(m.pointers(h[pair],one).argmax(-1)==two)
                wt=m.weights(sub,ctx[pair],h[pair],one,two)
                truth=sub["byte"].long()
                mat[pair,2]=wt.argmax(-1)==truth
                mat[pair,3]=(wt.topk(5).indices==truth[:,None]).any(-1)
            check.append(mat.cpu().numpy())
    shape=data['action'].shape
    return np.concatenate(out).reshape(*shape,-1),np.concatenate(check).reshape(*shape,-1) if oracle else None

def targets(data):
    if not torch.equal(data['action'].bool(),data['count']>0):
        raise ValueError('HOLD must have an empty target code; all TRADEs must have a positive component')
    return np.stack([data[k].cpu().numpy() for k in ('action','count','byte')]+
                    [data['order'][...,i].cpu().numpy() for i in (0,1)],axis=-1)

def proposal(out,mode,bias):
    sz=out[...,1:4].copy()
    sz[...,0]+=bias
    n=sz[...,:2 if mode=="specialist" else 3].argmax(-1)+1
    return n

def details(out,y,policy,days=None):
    a=y[...,0].astype(bool);n=y[...,1];g=out[...,0]>=policy["threshold"]
    size=proposal(out,policy["mode"],policy["bias"])
    truepair=n==2;one=n==1
    hit1=one&(size==1)&(out[...,4]+1==y[...,3])
    hit2=truepair&(size==2)&(out[...,5]+1==y[...,3])&(out[...,6]+1==y[...,4])&(out[...,7]==y[...,2])
    full=(hit1|hit2)&g
    cnt=lambda b:int(b.sum())
    result=dict(points=a.size,trades=cnt(a),tp=cnt(a&g),fp=cnt(~a&g),tn=cnt(~a&~g),fn=cnt(a&~g),
                single=cnt(one),pair=cnt(truepair),single_hits=cnt(hit1&g),pair_hits=cnt(hit2&g),
                single_codes_before_gate=cnt(hit1),pair_codes_before_gate=cnt(hit2),hits=cnt(full),simple=cnt(one|truepair),
                simple_recalled=cnt((one|truepair)&g),simple_size=cnt((one|truepair)&g&(n==size)),
                pair_ordered=cnt(truepair&g&(size==2)&(out[...,5]+1==y[...,3])&(out[...,6]+1==y[...,4])))
    result.update(accuracy=(result['tp']+result['tn'])/result['points'],simple_exact=result['hits']/result['simple'],
                  trade_recall=result['tp']/result['trades'],trade_precision=result['tp']/max(1,result['tp']+result['fp']))
    if days is not None:
        result['by_day']={str(d):[cnt(t[days==d]) for t in (np.ones_like(a),g==a,one|truepair,full)] for d in np.unique(days)}
    return result

def rules(out,y):
    scores=out[...,0].ravel();a=y[...,0].astype(bool).ravel()
    ix=np.argsort(-scores,kind="stable");ordered=scores[ix]
    # Evaluate all distinct thresholds including ties, never split equal scores.
    end=np.r_[np.where(ordered[:-1]!=ordered[1:])[0],len(ix)-1];pred=end+1
    tp=a[ix].cumsum()[end];acc=(tp+(~a).sum()-(pred-tp))/len(a)
    def at(j,mode,bias):return dict(threshold=float(ordered[end[j]]),mode=mode,bias=bias)
    options=[]
    for mode in ("specialist","routed"):
        for bias in (0.,.65,1.4,2.1):
            n=proposal(out,mode,bias);gc=y[...,1]
            hit=(gc==1)&(n==1)&(out[...,4]+1==y[...,3])
            hit|=(gc==2)&(n==2)&(out[...,5]+1==y[...,3])&(out[...,6]+1==y[...,4])&(out[...,7]==y[...,2])
            nh=hit.ravel()[ix].cumsum()[end]
            simple=nh/max(1,np.isin(gc,[1,2]).sum())
            utility=-np.maximum(0,ACTION_TARGET-acc)-np.maximum(0,SIMPLE_TARGET-simple)
            options.append(at(np.argmax(utility),mode,bias))
            for floor in (ACTION_TARGET,.92,1.):
                allow=acc>=floor
                if not allow.any():allow=acc==acc.max()
                cand=np.flatnonzero(allow)
                best=cand[np.lexsort((acc[cand],nh[cand]))[-1]]
                options.append(at(best,mode,bias))
    return options

def select(out,y,days):
    cal=validation_dates(days)
    options=rules(out[cal],y[cal])
    unique={(p['threshold'],p['mode'],p['bias']):p for p in options}
    candidates=[]
    for p in unique.values():
        v=details(out[~cal],y[~cal],p)
        candidates.append((grade(v),p,v))
    _,p,v=max(candidates,key=lambda row:row[0])
    return p,v,details(out[cal],y[cal],p)

@torch.no_grad()
def objective(m,data):
    m.eval(); tot=0.;count=0
    for ix in torch.arange(len(data['action']),device='cuda').split(48):
        r=rows(data,ix);v=float(m.loss(r))
        tot+=len(ix)*v;count+=len(ix)
    return tot/count

def train(arm):
    folder=ROOT/arm;folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(2)
    train,_=cache("train");prev,pdays=cache("pretrain");val,days=cache("validation")
    if arm=="traces":
        from memory import add_lags
        for d in (train,prev,val):add_lags(d)
    test,_=cache("test")
    if arm=="traces":add_lags(test)
    y=targets(val);m=build(train,arm)
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,betas=(.9,.98),weight_decay=.04)
    dates=[np.flatnonzero(pdays==d) for d in np.unique(pdays)]
    hist=[]
    for ep in range(EPOCHS+1):
        if ep:
            m.train();rng=np.random.default_rng(SEED+ep)
            order=torch.as_tensor(rng.permutation(len(train['action'])),device="cuda").split(32)
            tick=time.monotonic()
            for j,ix in enumerate(order,1):
                step=(ep-1)*len(order)+j
                lr=.0007*(step/60 if step<=60 else .08+.92*(1+math.cos(math.pi*(step-60)/(UPDATES-60)))/2)
                opt.param_groups[0]['lr']=lr
                extra=torch.tensor([rng.choice(dates[k]) for k in rng.integers(len(dates),size=8)],device="cuda")
                u,v=rows(train,ix),rows(prev,extra)
                r={k:torch.cat([u[k],v[k]]) for k in u}
                loss=m.loss(r)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if j==1 or j%50==0 or j==313:
                    fit.write(folder/'progress.json',dict(stage='train',epoch=ep,step=j,loss=float(loss.detach()),seconds_per_step=(time.monotonic()-tick)/j))
        out,_=outputs(m,val);p,v,cal=select(out,y,days)
        losses=dict(train=objective(m,train),validation=objective(m,val),test=objective(m,test))
        hist.append(dict(epoch=ep,policy=p,confirm=v,calibration=cal,loss=losses))
        fit.write(folder/'epochs.json',hist);fit.save(folder/f'epoch_{ep:02}.pt',dict(arm=arm,model=m.state_dict()))
        print(ep,losses,v['accuracy'],v['simple_exact'],v['single_hits'],v['pair_hits'],flush=True)
    best=max(hist[1:],key=lambda row:(*grade(row['confirm']),-row['loss']['validation']))
    path=folder/f"epoch_{best['epoch']:02}.pt"
    fit.write(folder/'selection.json',dict(**best,sha256=fit.digest(path),checkpoint=path.name))
    fit.write(folder/'progress.json',dict(stage='complete',epoch=EPOCHS,step=313))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('direct','anchored','traces','trajectory','constrained'));train(p.parse_args().arm)
