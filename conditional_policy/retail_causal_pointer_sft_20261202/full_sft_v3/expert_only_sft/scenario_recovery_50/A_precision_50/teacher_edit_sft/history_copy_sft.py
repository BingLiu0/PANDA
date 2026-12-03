"""Copy a native portfolio code from a prior executed TRADE only on the chosen support."""
import csv
import torch
from torch import nn
from sft_cache import HERE,data,write
from structure_sft import block,splits
from native_shape_sft import unpack

def maskkey(keys):
    order,_=unpack(keys)
    return ((2**(order-1).clamp_min(0))*(order>0)).sum(-1)
def maskbits(mask):
    return (mask.long()*(2**torch.arange(11,device=mask.device))).sum(1)

class CopyShape(nn.Module):
    def __init__(self):
        super().__init__()
        self.source=block(14,32,1,.22)
        self.context=block(48+6,40,1,.24)
    def scores(self,x,g,hist,chosen):
        x=x.float();g=g.float()
        bit=maskbits(chosen)
        matched=maskkey(hist)==bit[:,None]
        valid=(hist[:,:,0]>0)&matched
        prev=x[:,:,6:9].transpose(1,2)
        current=x[:,:,0];n=chosen.sum(1)
        distance=(prev-current[:,None]).abs()
        agree=(hist[:,None]==hist[:,:,None]).all(-1)&valid[:,None]
        visible_mass=(current*chosen).sum(1)
        common=torch.stack([n/11,visible_mass,(current*chosen).amax(1),current[:,-1],
                            chosen[:,-1].float(),((current>0)==chosen).all(1).float()],1)
        stat=torch.stack([g[:,2:5],(g[:,2:5]*65).clamp_min(1).rsqrt(),distance.sum(2),distance.amax(2),
                          prev.amax(2),prev[:,:,-1],agree.float().sum(2)/3,
                          torch.arange(3,device=g.device)[None].expand(len(g),-1)/2],2)
        src=self.source(torch.cat([stat,common[:,None].expand(-1,3,-1)],2)).squeeze(2)
        abstain=self.context(torch.cat([g,common],1))
        return torch.cat([abstain,src.masked_fill(~valid,-1e4)],1),valid
    def loss(self,d,ix):
        gold=d['gold'][ix];hist=d['prev'][ix]
        z,valid=self.scores(d['x'][ix],d['g'][ix],hist,d['w'][ix]>0)
        match=(gold[:,None]==hist).all(2)&valid
        allowed=torch.cat([~match.any(1,keepdim=True),match],1)
        return -z.log_softmax(1).masked_fill(~allowed,-1e4).logsumexp(1)
    def candidates(self,x,g,hist,key):
        order,_=unpack(key);s=(order[:,:,None]==torch.arange(1,12,device=x.device)[None,None]).any(1)
        z,valid=self.scores(x,g,hist,s)
        p=z.softmax(1)[:,1:]
        # Identical codes at different lags are the same categorical outcome.
        same=(hist[:,:,None]==hist[:,None]).all(-1)
        total=(same*p[:,None]).sum(2)*valid
        prob,j=total.max(1)
        return hist[torch.arange(len(x),device=x.device),j],prob,s.sum(1)

def train():
    torch.manual_seed(1322);torch.set_num_threads(1)
    def dataset(name):
        d=data(name);s=d['w']>0
        mask=(d['gold'][:,0]>0)&(s.sum(1)>1)&(maskkey(d['prev'])==maskbits(s)[:,None]).any(1)
        if name=='validation':mask&=splits(d)
        return {k:d[k][mask] for k in ('x','g','w','gold','prev')}
    a,b=dataset('train'),dataset('pretrain');d={k:torch.cat([a[k],b[k]]) for k in a}
    v=dataset('validation');m=CopyShape().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.07)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00005);best=1e9
    with (HERE/'copy_loss.csv').open('w') as f:
        c=csv.writer(f);c.writerow(['epoch','train_marginal_nll','val_marginal_nll'])
        for ep in range(1,51):
            m.train();total=0.
            for ix in torch.randperm(len(d['g']),device='cuda').split(1024):
                l=m.loss(d,ix).mean();opt.zero_grad(set_to_none=True);l.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=l.detach()*len(ix)
            sch.step();m.eval()
            with torch.no_grad():err=float(torch.cat([m.loss(v,i) for i in torch.arange(len(v['g']),device='cuda').split(1024)]).mean())
            row=[ep,float(total/len(d['g'])),err];c.writerow(row);f.flush()
            if err<best:
                best=err;torch.save(m.state_dict(),HERE/'copy.pt');write('copy_lock.json',dict(epoch=ep,val_nll=err,train=len(d['g']),val=len(v['g'])))
            if ep in (1,10,25,50):print(row,flush=True)
if __name__=='__main__':train()

