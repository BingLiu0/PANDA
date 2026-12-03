"""Learn ordered weights and a distribution over the actual native RVQ digits."""
import csv
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from sft_cache import HERE,data,write
from structure_sft import block,splits
from networks import CODEC

def unpack(key):
    order=key[...,0,None]//(12**torch.arange(11,device=key.device))%12
    power=256**torch.arange(4,device=key.device)
    digits=torch.cat([key[...,i,None]//power%256 for i in (1,2)],-1)
    return order,digits

def native_code(order,digit):
    t=order.device
    p=256**torch.arange(4,device=t)
    return torch.stack([(order*(12**torch.arange(11,device=t))).sum(1),(digit[:,:4]*p).sum(1),(digit[:,4:]*p).sum(1)],1)

class Shape(nn.Module):
    def __init__(self):
        super().__init__()
        self.asset=block(34+2,48,32,.15)
        self.ctx=block(48+64+11,72,48,.18)
        self.alloc=block(32+48,48,2,.15)
        self.init=block(48+32+33,64,64,.15)
        self.step=nn.Embedding(8,64);self.num=nn.Embedding(12,64)
        self.previous=nn.Embedding(256,64)
        self.cell=nn.GRUCell(64,64)
        self.digit=nn.Linear(64,256)
        self.mix=nn.Linear(64,4)
        self.register_buffer('numstages',torch.tensor([0]+[CODEC.selection[n]['stages'] for n in range(1,12)]))
        books=torch.zeros(12,8,256,11)
        for n in range(2,12):
            assert CODEC.selection[n]['transform']=='identity'
            s=int(self.numstages[n]);books[n,:s,:,:n]=torch.as_tensor(np.asarray(CODEC.books[n])[:s])
        self.register_buffer('books',books,persistent=False)
        self.register_buffer('prior',torch.zeros(12,8,256))
    def distribution(self,x,g,s,history,gold=None):
        x=x.float();g=g.float();y=s.sum(1);cur=x[:,:,0]*s
        can=cur/cur.sum(1,keepdim=True).clamp_min(1e-8)
        loc=self.asset(torch.cat([x,s[:,:,None].float(),can[:,:,None]],2))
        ctx=self.ctx(torch.cat([g,(loc*s[:,:,None]).sum(1)/y[:,None],
                    loc.masked_fill(~s[:,:,None],-1e4).amax(1),cur.sort(1,descending=True).values],1))
        z=self.alloc(torch.cat([loc,ctx[:,None].expand(-1,11,-1)],2))
        o=z[:,:,0].masked_fill(~s,-1e4);weight=z[:,:,1].masked_fill(~s,-1e4).softmax(1)
        active=torch.arange(11,device=x.device)[None]<y[:,None]
        if gold is None:
            order=(o.argsort(1,descending=True)+1)*active
            true_digits=None
        else:order,true_digits=unpack(gold)
        ix=(order-1).clamp_min(0)
        ranked=weight.gather(1,ix)*active
        selected=loc.gather(1,ix[:,:,None].expand(-1,-1,32))
        denom=(1/(1+torch.arange(11,device=x.device)))*active
        head=self.init(torch.cat([ctx,(selected*denom[:,:,None]).sum(1)/denom.sum(1,keepdim=True),
                    cur.gather(1,ix)*active,ranked,x[:,:,6].gather(1,ix)*active],1))+self.num(y)
        past,pd=unpack(history)
        valid=(past>0).sum(-1)==y[:,None]
        sims=((past[:,:,:,None]==order[:,None,None,:])&(past[:,:,:,None]>0)).any(3).sum(2)/y[:,None]
        score=2*sims-.65*torch.arange(3,device=x.device)[None]
        outcomes=torch.zeros((len(x),8),dtype=torch.long,device=x.device)
        ce=x.new_zeros(len(x));prev=torch.zeros_like(head)
        residual=ranked.sort(1,descending=True).values
        projected=can.gather(1,ix).sort(1,descending=True).values*active
        for j in range(int(self.numstages[y].max())):
            live=self.numstages[y]>j
            head=self.cell(self.step.weight[j]+prev,head)
            empirical=(self.digit(head)+self.prior[y,j]).log_softmax(1)
            bank=self.books[y,j]
            variance=bank.square().sum(2).mean(1).clamp_min(1e-10)
            def kernel(anchor,scale):
                dist=2*torch.bmm(bank,anchor[:,:,None]).squeeze(2)-bank.square().sum(2)
                return ((dist-dist.amax(1,keepdim=True))/(variance[:,None]*scale)+1e-9).clamp_min(-30).log_softmax(1)
            mix=self.mix(head)
            mix=mix.masked_fill(torch.stack([~live,~live,cur.sum(1)<.001,~valid.any(1)],1),-1e4).log_softmax(1)
            copying=torch.zeros_like(empirical).scatter_add(1,pd[:,:,j],score.masked_fill(~valid,-1e4).softmax(1)*valid)
            l=torch.logsumexp(torch.stack([empirical,kernel(residual,.05),kernel(projected,.008),
                                           copying.clamp_min(1e-24).log()],1)+mix[:,:,None],1)
            digit=l.argmax(1) if gold is None else true_digits[:,j]
            if gold is not None:ce=ce-l.gather(1,digit[:,None]).squeeze(1)*live
            outcomes[:,j]=digit*live
            prev=self.previous(digit)
            delta=bank[torch.arange(len(x),device=x.device),digit]*live[:,None]
            residual=residual-delta;projected=projected-delta
            valid=valid&(pd[:,:,j]==digit[:,None])
        if gold is None:return native_code(order,outcomes)
        ranked_o=o.gather(1,ix).masked_fill(~active,-1e4)
        lognorm=torch.logcumsumexp(ranked_o.flip([1]),1).flip([1])
        orderloss=((lognorm-ranked_o)*active).sum(1)/(y-1).clamp_min(1)
        return ce/self.numstages[y].clamp_min(1),orderloss,weight

def train():
    torch.manual_seed(1311);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    def subset(split):
        d=data(split);idx=(d['gold'][:,0]>0)&((d['w']>0).sum(1)>=2)
        if split=='validation':idx=idx&splits(d)
        return {k:d[k][idx] for k in ('x','g','prev','gold','w')}
    d,v=subset('train'),subset('validation');m=Shape().cuda()
    ns=(d['w']>0).sum(1);ns_v=(v['w']>0).sum(1)
    _,digits=unpack(d['gold'])
    for n in ns.unique().tolist():
        for j in range(int(m.numstages[n])):
            cnt=torch.bincount(digits[ns==n,j],minlength=256).float()
            m.prior[n,j]=(.5+cnt).log()*.65
    freq=torch.bincount(ns,minlength=12).float().clamp_min(1)
    wt=(freq.max()/freq).pow(.18).clamp_max(2.5)
    opt=torch.optim.AdamW(m.parameters(),lr=.00055,weight_decay=.06)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00006);best=1e9
    def loss(d,ix):
        w=d['w'][ix];ce,order,p=m.distribution(d['x'][ix],d['g'][ix],w>0,d['prev'][ix],d['gold'][ix])
        return ce+.65*order+1.8*.5*(p-w).abs().sum(1),ce
    with (HERE/'shape_loss.csv').open('w') as f:
        out=csv.writer(f);out.writerow(['epoch','train','val','val_digit_ce','val_macro_digit_ce','selection_loss'])
        for ep in range(1,51):
            m.train();num=0.;den=0.
            for ix in torch.randperm(len(ns),device='cuda').split(1280):
                per,_=loss(d,ix);a=wt[ns[ix]];l=(a*per).sum()/a.sum()
                opt.zero_grad(set_to_none=True);l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                num+=(a*per.detach()).sum();den+=a.sum()
            sch.step();m.eval();ce=torch.zeros(12,device='cuda');val=0.
            with torch.no_grad():
                for ix in torch.arange(len(ns_v),device='cuda').split(1280):
                    per,digits_loss=loss(v,ix);val+=per.sum();ce.scatter_add_(0,ns_v[ix],digits_loss)
            counts=torch.bincount(ns_v,minlength=12);macro=(ce[counts>0]/counts[counts>0]).mean()
            crit=float(.8*val/len(ns_v)+.2*macro)
            row=[ep,float(num/den),float(val/len(ns_v)),float(ce.sum()/len(ns_v)),float(macro),crit]
            out.writerow(row);f.flush()
            if crit<best:
                best=crit;torch.save(m.state_dict(),HERE/'shape.pt');write('shape_lock.json',dict(epoch=ep,loss=crit))
            if ep in (1,10,25,50):print(row,flush=True)

if __name__=='__main__':train()

