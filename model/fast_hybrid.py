"""Vectorized Top-1 equivalent of the validation-locked hybrid search, for sequential replay."""
import numpy as np
import torch
from torch.nn import functional as F
from hybrid import Hybrid
from networks import tensor,blob
import json


class LiveHybrid:
    def __init__(self,label):
        self.hybrid=Hybrid(label);self.folder=self.hybrid.folder
        self.vocab=self.hybrid.vocab
        self.order=np.argsort(self.vocab)
        self.sorted=self.vocab[self.order]
        self.keys=self.vocab.view("i8").reshape(-1,3)
        lock=json.loads((self.folder/'lock.json').read_text())
        self.offset=tensor(np.array(lock['offset'],'f4'));self.threshold=lock['threshold']
        self.arity=torch.arange(1,12,device='cuda')
        self.ix=torch.arange(11,device='cuda')
    @torch.inference_mode()
    def ranked(self,xx,m,hist,empty,keys,return_options=False):
        agent=self.hybrid;o=agent.open;B=len(xx);ar=torch.arange(B,device=xx.device)
        g,logit=agent.closed(xx,m,empty);p=logit.softmax(1);k=len(self.vocab)
        c=p[:,:k].clone();cp=p[:,k+1:]
        c.scatter_add_(1,m.clamp_max(k-1),cp*(m<k));sc,idx=c.topk(512)
        hist_score=((m[:,:,None]==m[:,None,:])*cp[:,None]).sum(2).masked_fill((m<k)|(m==empty),-1.)
        sc=torch.cat([sc,hist_score],1);ids=torch.cat([idx,m],1);ck=keys[ids]
        size=(ck[:,:,0,None]//(12**self.ix)%12>0).sum(2).clamp_max(3)
        scores=[];choices=[]
        for i in (1,2,3):
            s,j=sc.masked_fill(size!=i,-1.).max(1)
            scores.append(s.clamp_min(1e-9).log());choices.append(ck[ar,j])
        e,h,go,count=o.state(xx,hist)
        n=self.arity[None].expand(B,-1).reshape(-1)
        ee=e[:,None].expand(-1,11,-1,-1).reshape(-1,11,72)
        hh=h[:,None].expand(-1,11,-1).reshape(-1,96)
        cx,mem=o.member_scores(ee,hh,n)
        mask=mem.argsort(1,descending=True).argsort(1)<n[:,None]
        w,ql=o.allocation(ee,cx,mask)
        bank=o.banks[n];valid=bank[:,:,0]>=0
        logq=ql.masked_fill(~torch.cat([valid,torch.ones_like(valid[:,:1])],1),-1e5).log_softmax(1)
        vs,js=logq[:,:64].max(1);use_cont=logq[:,64]-2>vs
        sc_open=(torch.maximum(vs,logq[:,64]-2)+torch.where(mask,F.logsigmoid(mem),F.logsigmoid(-mem)).mean(1)).reshape(B,11)+count.log_softmax(1)
        # Ties in topk can choose a different zero-logit template. The matching check below uses trained weights.
        hi=sc_open[:,2:].argmax(1)+2;zs=[torch.zeros_like(hi),torch.ones_like(hi),hi]
        for i in zs:scores.append(sc_open[ar,i])
        vals=torch.stack(scores,1)+self.offset;winner=vals.argmax(1)
        if return_options:
            positions=torch.stack(zs,1)
            ix=(ar[:,None]*11+positions).reshape(-1)
            values,order=w[ix].sort(dim=1,descending=True,stable=True)
            reg=agent.q.encode(values,order,n[ix])
            common=torch.cat([reg[:,:1],bank[ix,js[ix]]],1)
            generated=torch.where(use_cont[ix,None],reg,common).reshape(B,3,3)
            code=torch.cat([torch.stack(choices,1),generated],1)
            counts=((code[:,:3,0,None]//(12**self.ix))%12>0).sum(2).clamp_max(3)
            valid=torch.cat([counts==self.ix[1:4],torch.ones_like(counts,dtype=torch.bool)],1)
            return .5*(go+g),code,vals,valid
        old=torch.stack(choices,1)[ar,winner.clamp_max(2)]
        pos=torch.stack(zs,1)[ar,(winner-3).clamp(0,2)]
        ix=ar*11+pos;vs,order=w[ix].sort(dim=1,descending=True,stable=True)
        reg=agent.q.encode(vs,order,n[ix]);common=torch.cat([reg[:,:1],bank[ix,js[ix]]],1)
        alt=torch.where(use_cont[ix,None],reg,common)
        return .5*(go+g),torch.where((winner>=3)[:,None],alt,old)
    def predict(self,x,memory,memw):
        unknown,inv=np.unique(blob(memory),return_inverse=True)
        pos=self.sorted.searchsorted(unknown).clip(0,len(self.sorted)-1)
        known=self.sorted[pos]==unknown;zero=np.zeros(1,dtype='V24')
        extra=np.union1d(unknown[~known],zero)
        local=np.where(known,self.order[pos],len(self.vocab)+np.searchsorted(extra,unknown))
        keys=np.concatenate([self.keys,extra.view('i8').reshape(-1,3)])
        empty=len(self.vocab)+int(np.searchsorted(extra,zero)[0])
        g,pick=self.ranked(tensor(x),tensor(local[inv].reshape(memory.shape[:2])),tensor(memw.astype('f4')),empty,tensor(keys))
        return (g>=self.threshold).cpu().numpy(),pick.cpu().numpy()


def parity(label):
    from experiment import Dataset
    live=LiveHybrid(label);a=live.hybrid;s=Dataset(label,'validation',a.vocab,a.banks)
    ix=np.random.default_rng(499).choice(len(s.idx),4096,False)
    for b in np.array_split(ix,16):
        m=s.m[b].long();w=s.w[m]
        g,fc,sc,_,_=a.proposals(s.x[b],m,w,s.empty,s.keys,True)
        k=fc[torch.arange(len(b),device='cuda'),(sc+live.offset).argmax(1)]
        quick,ans=live.ranked(s.x[b],m,w,s.empty,s.keys)
        assert torch.equal(k,ans),(k!=ans).any(1).sum()
        assert torch.allclose(g,quick,atol=2e-5)
    print('live/offline parity',label,len(ix),flush=True)


if __name__=='__main__':
    parity('new')
