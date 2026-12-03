import argparse,json,sys,math
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
root=Path(__file__).resolve().parent
device='cuda'
torch.set_num_threads(2)
def blob(a):
    return np.ascontiguousarray(a).view('V24').reshape(a.shape[:-1])
def getvocab():
    z=np.load(root/'joint_train.npz');y=blob(z['y'])[z['action']==1]
    keys,counts=np.unique(y,return_counts=True)
    return keys[np.argsort(-counts,kind='stable')[:1024]]
class Split:
    def __init__(self,name,vocab):
        z=np.load(root/f'joint_{name}.npz')
        self.x=torch.as_tensor(z['x'],device=device)
        self.g=z['group']
        self.a=torch.as_tensor(z['action'],device=device).bool()
        y,m=blob(z['y']),blob(z['m'])
        # Split-local IDs for exact matching only, including unseen tokens. Model input
        # for a token absent from training vocabulary is always the shared OOV embedding.
        other=np.setdiff1d(np.unique(np.concatenate([m.ravel(),y.ravel()])),vocab)
        allkeys=np.concatenate([vocab,other]);order=np.argsort(allkeys)
        def lookup(k):
            return torch.tensor(order[np.searchsorted(allkeys[order],k)],device=device,dtype=torch.int32)
        self.y=lookup(y);self.m=lookup(m)
        self.empty=int(order[np.searchsorted(allkeys[order],blob(np.zeros((1,3),np.int64))[0])])
        self.p=None if name=='train' else torch.tensor(np.load(root/f'greedy_{name}.npz')['prob'],device=device)
        self.keys=allkeys
class Head(nn.Module):
    def __init__(self,d,k,mode):
        super().__init__();self.k=k;self.mode=mode
        self.emb=nn.Embedding(k+1,24)
        self.stem=nn.Sequential(nn.Linear(d+8*24,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.2),nn.Linear(256,192),nn.LayerNorm(192),nn.SiLU())
        self.temporal=nn.ModuleList([nn.Conv1d(192,192,3,dilation=q) for q in [1,2,4,8]]) if mode=='temporal' else nn.ModuleList()
        self.drop=nn.Dropout(.15);self.out=nn.Linear(192,k+1+8)
    def forward(self,x,m,empty):
        h=self.stem(torch.cat([x,self.emb(m.clamp_max(self.k).long()).flatten(-2)],-1))
        for j,layer in enumerate(self.temporal):
            a=F.pad(h.transpose(1,2),(2*(2**j),0))
            h=h+self.drop(F.silu(layer(a).transpose(1,2)))
        raw=self.out(self.drop(h))
        return torch.cat([raw[...,:self.k+1],raw[...,self.k+1:].masked_fill(m==empty,-1e8)],-1)
    def objective(self,s,b):
        m,y=s.m[b],s.y[b];logits=self(s.x[b],m,s.empty)[s.a[b]]
        m,y=m[s.a[b]],y[s.a[b]]
        logp=logits.log_softmax(-1)
        copies=m==y[:,None]
        token=y.clamp_max(self.k).long()
        base=logp.gather(1,token[:,None]).masked_fill(((y>=self.k)&copies.any(1))[:,None],-1e8)
        paths=torch.cat([base,logp[:,self.k+1:].masked_fill(~copies,-1e8)],1)
        return -paths.logsumexp(1).mean()
    @torch.inference_mode()
    def predict(self,s):
        rows=[]
        for b in range(0,len(s.x),40):
            m=s.m[b:b+40].long()
            p=self(s.x[b:b+40],m,s.empty).softmax(-1);base=p[...,:self.k].clone()
            cp=p[...,self.k+1:]
            base.scatter_add_(-1,m.clamp_max(self.k-1),cp*(m<self.k))
            same=m[...,None]==m[...,None,:]
            extra=(same*cp[...,None,:]).sum(-1).masked_fill((m<self.k)|(m==s.empty),-1)
            a,i=base.max(-1);c,j=extra.max(-1)
            rows.append(torch.where(a>=c,i,m.gather(-1,j[...,None])[...,0]))
        return torch.cat(rows)
def results(pred,s):
    trade=s.a
    gate=s.p>=.25091278553009033
    hit=(pred==s.y)&trade
    return dict(n=int(trade.sum()),correct=int((hit&gate).sum()),exact=float((hit&gate).sum()/trade.sum()),forced_exact=float(hit.sum()/trade.sum()),predicted_trade=float(gate.float().mean()))
def main():
    mode=sys.argv[1];torch.manual_seed(1293);rng=np.random.default_rng(1293)
    out=root/mode;out.mkdir(exist_ok=True);vocab=getvocab();np.save(out/'vocab.npy',vocab)
    tr=Split('train',vocab);va=Split('validation',vocab)
    coverage=((va.y<len(vocab))|(va.m==va.y[...,None]).any(-1))
    print('conditional vocabulary and history candidate coverage',coverage[va.a].float().mean().item(),flush=True)
    m=Head(tr.x.shape[-1],len(vocab),mode).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.0006,weight_decay=.015)
    groups=[np.flatnonzero(tr.g==i) for i in np.unique(tr.g)]
    best=-1;stale=0
    for ep in range(1,51):
        m.train();ix=rng.permutation(np.concatenate([rng.choice(g,4,replace=False) for g in groups]));losses=[]
        for b in np.array_split(ix,math.ceil(len(ix)/32)):
            loss=m.objective(tr,b)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            losses.append(float(loss.detach()))
        m.eval();pred=m.predict(va);res=results(pred,va)
        res.update(epoch=ep,train_loss=np.mean(losses));print(json.dumps(res),flush=True)
        if res['exact']>best:
            best=res['exact'];stale=0
            torch.save(dict(epoch=ep,state=m.state_dict(),mode=mode,d=tr.x.shape[-1],k=len(vocab)),out/'best.pt')
            predkeys=va.keys[pred.cpu().numpy()].view(np.int64).reshape(*pred.shape,3)
            np.save(out/'validation_predictions.npy',predkeys)
            (out/'validation.json').write_text(json.dumps(res))
        else:
            stale+=1
            if stale==4:
                for g in opt.param_groups:g['lr']*=.4
            if stale>=9:break
if __name__=='__main__':main()
