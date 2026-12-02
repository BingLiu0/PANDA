"""Supervised training for the two proposal heads of the portfolio policy."""
import json
import sys
import numpy as np
import torch
from paths import HERE,CHECKPOINTS,DATA
from networks import Open,Closed,Quantizer,decode_keys,tensor,blob

def source(label,split):
    if label != 'new':
        raise ValueError('This release uses the account-specific expert.')
    return HERE/'data'/split/'joint.npz'

def train_vocab(label):
    z=np.load(source(label,'train'));a=z['action'].astype(bool)
    targets=z['y'][a];unique,counts=np.unique(blob(targets),return_counts=True)
    vocab=unique[np.argsort(-counts,kind='stable')[:4096]]
    n=((targets[:,0,None]//12**np.arange(11))%12>0).sum(1)
    banks=np.full((12,64,2),-1,'i8')
    for k in np.unique(n):
        vals,c=np.unique(targets[n==k,1:],axis=0,return_counts=True)
        vals=vals[np.argsort(-c,kind='stable')[:64]];banks[k,:len(vals)]=vals
    return vocab,banks


class Dataset:
    def __init__(self,label,split,vocab,banks,training=False):
        z=np.load(source(label,split));a=z['action'].ravel().astype(bool)
        raw=z['y'].reshape(-1,3);hist=z['m'].reshape(-1,8,3)
        ablob=blob(raw);mblob=blob(hist)
        other=np.setdiff1d(np.unique(np.r_[ablob,mblob.ravel(),blob(np.zeros((1,3),'i8'))]),vocab)
        keys=np.r_[vocab,other];order=keys.argsort()
        def ids(b):return order[np.searchsorted(keys[order],b)]
        self.empty=int(ids(blob(np.zeros((1,3),'i8')))[0])
        ks=keys.view('i8').reshape(-1,3);self.keys=tensor(ks);ww=decode_keys(ks);self.w=tensor(ww)
        self.y=tensor(ids(ablob).astype('i4'));self.m=tensor(ids(mblob).astype('i4'))
        self.a=tensor(a);self.x=tensor(z['x'].reshape(len(a),133))
        self.event=(z['group'][:,None]*78+np.arange(78)).ravel()
        self.date=np.repeat(z['day'][z['group']],78);self.idx=np.arange(len(a))
        sizes=(ww>0).sum(1);self.count=sizes[ids(ablob)]
        if not training:return
        sr=np.load(HERE/'data'/split/'shared.npz')
        self.slot=tensor(self.event.astype('i4'))
        self.path=tensor(sr['path'].reshape(-1,sr['path'].shape[-2],11))
        pm=z['perm'].reshape(-1,11)
        self.perm=tensor(pm)
        panel=np.load(DATA/'market/panel.npz');bars,fill,delayed=panel['bars'],panel['fill'],panel['delayed']
        orig=np.load(DATA/'output/sft'/split/'trajectories.npz');ratios=[]
        for d,p in zip(orig['day'],orig['pool']):
            visible=np.vstack([bars[d-1,-1,p,3],delayed[d,:77][:,p]])
            ratios.append(np.column_stack([fill[d][:,p]/visible,np.ones(78)]))
        ratio=np.take_along_axis(np.array(ratios).reshape(-1,11)[self.event],pm,axis=1)
        current=torch.cat([self.x[:,:120].reshape(-1,10,12)[:,:,0],self.x[:,121:122]],1)*tensor(ratio.astype('f4'))
        self.fill_weights=current/current.sum(1,keepdim=True)
        target=np.full(len(ks),64,'i8')
        for size in range(1,12):
            lut={tuple(row):i for i,row in enumerate(banks[size]) if row[0]>=0}
            ix=np.where(sizes==size)[0];target[ix]=[lut.get(tuple(k),64) for k in ks[ix,1:]]
        self.shape=tensor(target)
        self.ordered=np.argsort(self.event,kind='stable');_,freq=np.unique(self.event,return_counts=True)
        self.freq=freq;self.starts=np.r_[0,np.cumsum(freq)[:-1]]
        self.strata=[np.where(a&(np.minimum(self.count,3)==k))[0] for k in (1,2,3)]
    def batches(self,rng):
        # Every scenario and time is represented once on the natural gate path.
        main=rng.permutation(self.ordered[self.starts+rng.integers(self.freq)])
        for start in range(0,len(main),384):
            natural=main[start:start+384];extra=[rng.choice(ix,32) for ix in self.strata]
            b=np.concatenate([natural,*extra]);nat=torch.arange(len(b),device='cuda')<len(natural)
            yield tensor(b),nat


@torch.inference_mode()
def evaluate(model,s,quant,rows=None,threshold=None,wide=False,keep=False):
    model.eval();rows=s.idx if rows is None else rows
    target=s.keys[s.y[rows].long()].cpu().numpy();act=s.a[rows].cpu().numpy()
    prob=[];matches=[];covered=[];preds=[]
    for b in np.array_split(rows,max(1,int(np.ceil(len(rows)/1024)))):
        m=s.m[b].long()
        g,y,can,valid=model.propose(s.x[b],m,s.w[m],s.empty,s.keys,quant,wide)
        ok=s.keys[s.y[b].long()]
        prob.append(g.cpu().numpy());matches.append((y==ok).all(1).cpu().numpy())
        covered.append(((can==ok[:,None]).all(2)&valid).any(1).cpu().numpy())
        if keep:preds.append(y.cpu().numpy())
    g=np.concatenate(prob);eq=np.concatenate(matches);cov=np.concatenate(covered)
    if threshold is None:threshold=float(np.quantile(g,1-act.mean(),method='higher'))
    go=g>=threshold;hit=go&eq&act
    out=dict(n=len(rows),expert=int(act.sum()),correct=int(hit.sum()),exact=float(hit.sum()/act.sum()),
             trades=int(go.sum()),decision_exact=float((hit|(~act&~go)).mean()),threshold=threshold,
             coverage=float(cov[act].mean()),forced_exact=float(eq[act].mean()),size={})
    for k in (1,2,3):
        z=act&(np.minimum(s.count[rows],3)==k)
        out['size'][k]=dict(n=int(z.sum()),correct=int(hit[z].sum()),exact=float(hit[z].mean()),coverage=float(cov[z].mean()))
    if keep:
        out['by_day']=[[int(day),int((act&(s.date[rows]==day)).sum()),int((hit&(s.date[rows]==day)).sum())] for day in np.unique(s.date[rows])]
    return out


def main(label,kind):
    torch.manual_seed(6735);rng=np.random.default_rng(6735)
    torch.set_num_threads(2)
    out=CHECKPOINTS/f'{label}_{kind}';out.mkdir(parents=True,exist_ok=True)
    vocab,banks=train_vocab(label);np.savez(out/'lookup.npz',vocab=vocab,banks=banks)
    tr=Dataset(label,'train',vocab,banks,True);va=Dataset(label,'validation',vocab,banks)
    if kind not in ('closed','open'):
        raise ValueError('Expected the closed or open proposal head.')
    model=(Open(banks) if kind=='open' else Closed(vocab)).cuda()
    q=Quantizer()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.025)
    dev=np.sort(np.random.default_rng(982).choice(len(va.idx),24000,replace=False))
    best=-1.;stale=0;curve=[]
    for ep in range(1,21):
        model.train();losses=[]
        for b,nat in tr.batches(rng):
            loss=model.loss(tr,b,nat);opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(loss.detach())
        s=evaluate(model,va,q,dev,wide=False);score=s['exact'];curve.append([ep,float(torch.stack(losses).mean()),score])
        print(label,kind,curve[-1],flush=True)
        if score>best:
            best=score;stale=0;torch.save(dict(state=model.state_dict(),epoch=ep),out/'best.pt')
        else:
            stale+=1
            if stale==2:
                for g in opt.param_groups:g['lr']*=.5
            if stale==5:break
    (out/'epochs.json').write_text(json.dumps(curve))
    ck=torch.load(out/'best.pt',weights_only=True);model.load_state_dict(ck['state']);del tr
    val=evaluate(model,va,q,wide=True,keep=True)
    del va
    te=Dataset(label,'test',vocab,banks)
    test=evaluate(model,te,q,threshold=val['threshold'],wide=True,keep=True)
    (out/'metrics.json').write_text(json.dumps(dict(epoch=ck['epoch'],validation=val,test=test),indent=2))
    print(label,kind,'test',test['exact'],test['coverage'],flush=True)

if __name__=='__main__':main(*sys.argv[1:3])
