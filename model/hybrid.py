"""Validation-locked arbitration between broad frequent-code proposals and open set/weight proposals."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from paths import CHECKPOINTS
from experiment import Dataset,Open,Closed,Quantizer,tensor,HERE


class Hybrid:
    def __init__(self,label):
        self.label=label;self.folder=CHECKPOINTS/f'{label}_hybrid';self.folder.mkdir(parents=True,exist_ok=True)
        base=CHECKPOINTS;look=np.load(base/f'{label}_closed/lookup.npz')
        self.vocab=look['vocab'];self.banks=look['banks']
        self.closed=Closed(self.vocab).cuda().eval();self.open=Open(self.banks).cuda().eval()
        for kind,net in [('closed',self.closed),('open',self.open)]:
            net.load_state_dict(torch.load(base/f'{label}_{kind}/best.pt',weights_only=True)['state'])
        self.q=Quantizer()
    @torch.inference_mode()
    def proposals(self,x,m,hist,empty,keys,wide):
        gc,raw=self.closed(x,m,empty);p=raw.softmax(1);k=len(self.vocab)
        sim=(m[:,:,None]==m[:,None,:]);cp=p[:,k+1:];common=p[:,:k].clone()
        common.scatter_add_(1,m.clamp_max(k-1),cp*(m<k))
        sc,idx=common.topk(512,dim=1)
        other=(sim*cp[:,None]).sum(2).masked_fill((m<k)|(m==empty),-1.)
        ids=torch.cat([idx,m],1);scores=torch.cat([sc,other],1)
        cc=keys[ids];valid=scores>=0
        n=((cc[:,:,0,None]//(12**torch.arange(11,device=x.device)))%12>0).sum(2)
        e,h,go,cnt=self.open.state(x,hist)
        loc=torch.arange(len(x),device=x.device);family=[];evidence=[];cover=[cc];ok=[valid]
        for size in (1,2,3):
            class_mask=(n.clamp_max(3)==size)&valid
            v,j=scores.masked_fill(~class_mask,-1).max(1)
            family.append(cc[loc,j]);evidence.append(v.clamp_min(1e-9).log())
        # Open candidates get separate scores for each family, avoiding a shared UNKNOWN score across sizes.
        for size in (1,2,3):
            choices=[size] if size<3 else list(range(3,12))
            fs=[];fc=[];fv=[]
            for nk in choices:
                n1=torch.full((len(x),),nk,device=x.device,dtype=torch.long)
                cx,mem=self.open.member_scores(e,h,n1);rank=mem.argsort(1,descending=True).argsort(1)
                mask=rank<nk
                w,ql=self.open.allocation(e,cx,mask)
                val,order=w.sort(dim=1,descending=True,stable=True)
                reg=self.q.encode(val,order,n1);bank=self.open.banks[nk]
                active=bank[:,0]>=0
                probs=ql.masked_fill(~torch.cat([active,torch.ones_like(active[:1])])[None],-1e5).log_softmax(1)
                vs,js=probs[:,:64].topk(8 if wide else 1,dim=1)
                can=torch.cat([reg[:,None,:1].expand(-1,js.shape[1],-1),bank[js]],2)
                # Discount a continuous route's exact-hit probability relative to aggregate unseen mass.
                fs.append(torch.cat([vs,probs[:,64:65]-2],1)+cnt.log_softmax(1)[:,nk-1:nk]+
                          torch.where(mask,F.logsigmoid(mem),F.logsigmoid(-mem)).mean(1,keepdim=True))
                fc.append(torch.cat([can,reg[:,None,:]],1))
                fv.append(torch.cat([active[js],torch.ones_like(active[js[:,:1]])],1))
            v=torch.cat(fs,1);c=torch.cat(fc,1);a=torch.cat(fv,1);v,j=v.masked_fill(~a,-1e8).max(1)
            family.append(c[loc,j]);evidence.append(v);cover.append(c);ok.append(a)
        return .5*(gc+go),torch.stack(family,1),torch.stack(evidence,1),torch.cat(cover,1),torch.cat(ok,1)


def collect(agent,tag):
    s=Dataset(agent.label,tag,agent.vocab,agent.banks)
    scores=[];candidates=[];gate=[];cov=[];valid=[]
    for b in np.array_split(s.idx,int(np.ceil(len(s.idx)/512))):
        m=s.m[b].long()
        g,e,sc,can,ok=agent.proposals(s.x[b],m,s.w[m],s.empty,s.keys,True)
        gold=s.keys[s.y[b].long()]
        scores.append(sc.cpu().numpy());gate.append(g.cpu().numpy());candidates.append((e==gold[:,None]).all(2).cpu().numpy())
        cov.append(((can==gold[:,None]).all(2)&ok).any(1).cpu().numpy())
    return dict(sc=np.concatenate(scores),hit=np.concatenate(candidates),gate=np.concatenate(gate),cov=np.concatenate(cov),a=s.a.cpu().numpy(),count=np.minimum(s.count,3),day=s.date)


def evaluate(d,rows,offset,threshold):
    chosen=(d['sc']+offset).argmax(1);hit=d['hit'][np.arange(len(chosen)),chosen]
    a=d['a']&rows;g=(d['gate']>=threshold)&rows;correct=a&g&hit
    out=dict(n=int(rows.sum()),expert=int(a.sum()),correct=int(correct.sum()),exact=float(correct.sum()/a.sum()),
             coverage=float(d['cov'][a].mean()),trades=int(g.sum()),decision_exact=float((correct|(~d['a']&~g&rows)).sum()/rows.sum()),
             size={},by_day=[])
    for i in (1,2,3):
        m=a&(d['count']==i)
        out['size'][i]=dict(n=int(m.sum()),correct=int(correct[m].sum()),exact=float(correct[m].mean()),coverage=float(d['cov'][m].mean()))
    for date in np.unique(d['day'][rows]):
        mask=d['day']==date;out['by_day'].append([int(date),int(a[mask].sum()),int(correct[mask].sum())])
    return out


def main(label):
    agent=Hybrid(label);v=collect(agent,'validation')
    dates=np.random.default_rng(417).permutation(np.unique(v['day']))
    cal=np.isin(v['day'],dates[::2]);confirmation=~cal
    t=float(np.quantile(v['gate'][cal],1-v['a'][cal].mean(),method='higher'))
    options=[]
    for b in (0.,.75,1.5,2.25):
        for o in (-2.,0.,2.):
            bias=np.array([0,b,1.5*b,o,o+b,o+1.5*b]);row=evaluate(v,cal,bias,t)
            options.append((row['exact'],bias,row))
    _,bias,_=max(options,key=lambda item:item[0])
    full=np.ones_like(cal)
    vout=evaluate(v,full,bias,t)
    lock=dict(offset=bias.tolist(),threshold=t,validation=vout,confirmation=evaluate(v,confirmation,bias,t))
    (agent.folder/'lock.json').write_text(json.dumps(lock,indent=2))
    test=collect(agent,'test')
    out=evaluate(test,np.ones_like(test['a']),bias,t)
    (agent.folder/'metrics.json').write_text(json.dumps(dict(validation=vout,test=out),indent=2))
    print(label,out['exact'],out['size'],out['coverage'],flush=True)


if __name__=='__main__':main(sys.argv[1])
