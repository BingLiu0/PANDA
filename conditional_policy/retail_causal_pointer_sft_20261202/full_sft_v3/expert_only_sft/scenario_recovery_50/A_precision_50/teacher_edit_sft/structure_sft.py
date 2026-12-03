"""Teacher-forced direct structure vs current-portfolio edit supervision."""
import csv
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sft_cache import HERE, data, write

def block(i,h,o,drop):
    return nn.Sequential(nn.Linear(i,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,o))

def splits(v):
    days=v['day'].unique().sort().values
    return v['day'] < days[len(days)//2]

class Structure(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.local=block(34,48,32,.12)
        self.context=block(48+4*32,80,48,.2)
        self.member=block(80,48,1,.15)
        self.size=nn.Linear(48,11)
        self.edit=nn.Linear(48,144)
        self.register_buffer('grid',torch.arange(12))

    def forward(self,x,g):
        held=x[:,:,1].bool()
        h=self.local(x.float())
        pools=[h.mean(1),h.amax(1)]
        for mask in (held,~held):
            pools.append((h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))
        c=self.context(torch.cat([g.float(),*pools],1))
        m=self.member(torch.cat([h,c[:,None].expand(-1,11,-1)],2)).squeeze(2)
        n=self.size(c)
        groups=self.edit(c).reshape(-1,12,12)
        kept,added=self.grid[:,None],self.grid[None,:]
        nh=held.sum(1)[:,None,None]
        legal=(kept<=nh)&(added<=11-nh)&(kept+added>=1)
        return m,n,groups.masked_fill(~legal,-1e4)
    def predict(self,x,g):
        m,n,groups=self(x,g);held=x[:,:,1].bool()
        rank=lambda z:z.argsort(1,descending=True).argsort(1)
        if self.mode=='direct':
            return rank(m)<(n.argmax(1)+1)[:,None]
        joint=groups.flatten(1).argmax(1)
        return ((rank(m.masked_fill(~held,-1e4))<(joint//12)[:,None])&held)|((rank(m.masked_fill(held,-1e4))<(joint%12)[:,None])&~held)

def targets(d):
    ix=torch.where(d['gold'][:,0]>0)[0]
    return {k:d[k][ix] for k in ('x','g','w','day','gold')}

def observations(d,ix):
    x=d['x'][ix];g=d['g'][ix];s=d['w'][ix]>0
    return x,g,s

def losses(model,x,g,s):
    m,n,j=model(x,g); k=s.sum(1); held=x[:,:,1].bool()
    y=12*(s&held).sum(1)+(s&~held).sum(1)
    bce=F.binary_cross_entropy_with_logits(m,s.float(),reduction='none')
    pos=(bce*s).sum(1)/k
    neg=(bce*~s).sum(1)/(11-k).clamp_min(1)
    cnt=F.cross_entropy(n,k-1,reduction='none')
    edit=F.cross_entropy(j.flatten(1),y,reduction='none')
    return .65*(pos+neg) + (cnt if model.mode=='direct' else edit+.18*cnt)

def train(mode):
    torch.manual_seed(1307);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    d=targets(data('train'));v=targets(data('validation'))
    if mode=='edit_wide':
        early=targets(data('pretrain'))
        # Earlier market indices refer to a different price panel.
        early['day']=-1-early['day']
        d={k:torch.cat([d[k],early[k]]) for k in d}
    vi=splits(v).nonzero().flatten()
    ns=(d['w']>0).sum(1)
    freq=torch.bincount(ns,minlength=12).float().clamp_min(1)
    wt=(freq.max()/freq).pow(.20).clamp_max(2.5)
    from reader import OUT as corpus_dir
    def event_weights(split):
        with np.load(corpus_dir/'data'/split/'field_targets.npz') as z:
            z=z['trade_code_weight'].flatten()
        return torch.as_tensor(z[z>0],device='cuda')
    event=event_weights('train')
    if mode=='edit_wide':event=torch.cat([event,event_weights('pretrain')])
    assert len(event)==len(ns) and event.min()>0 and event.max()<=1
    # The dataset records 1 / number of accounts with the same group, slot and exact teacher target.
    weights=wt[ns]*event.pow(.25)
    m=Structure(mode).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00009)
    best=-1
    with (HERE/(mode+'_loss.csv')).open('w') as f:
        out=csv.writer(f);out.writerow(['epoch','train_weighted','val_natural_loss','val_support','val_macro_support','val_count','score'])
        for ep in range(1,51):
            m.train();total=torch.zeros((),device='cuda');den=total.clone()
            for ix in torch.randperm(len(ns),device='cuda').split(1024):
                x,g,s=observations(d,ix);per=losses(m,x,g,s);w=weights[ix]
                loss=(per*w).sum()/w.sum()
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
                total+=(per.detach()*w).sum();den+=w.sum()
            sched.step();m.eval();acc=torch.zeros(12,device='cuda');num=acc.clone();ce=total.new_zeros(());cnt=ce.clone()
            with torch.no_grad():
                for ix in vi.split(1536):
                    x,g,s=observations(v,ix);k=s.sum(1);pr=m.predict(x,g)
                    acc.scatter_add_(0,k,(pr==s).all(1).float());num+=torch.bincount(k,minlength=12)
                    ce+=losses(m,x,g,s).sum();cnt+=(k==pr.sum(1)).sum()
            macro=float((acc[num>0]/num[num>0]).mean());micro=float(acc.sum()/num.sum())
            score=.65*micro+.35*macro
            row=[ep,float(total/den),float(ce/len(vi)),micro,macro,float(cnt/len(vi)),score]
            out.writerow(row);f.flush()
            if score>best:
                best=score;torch.save(m.state_dict(),HERE/(mode+'.pt'))
                write(mode+'_lock.json',dict(epoch=ep,score=score,validation_rows=len(vi),unique_train_clusters=round(float(event.sum())),max_repeat=round(float(1/event.min()))))
            if ep in (1,10,25,50):print(mode,row,flush=True)

if __name__=='__main__':train(sys.argv[1])

