"""Factor a portfolio into observable support edits, true-size conditioned members, native digits."""
import csv
import torch
from torch import nn
from torch.nn import functional as F
from sft_cache import HERE,data,write
from structure_sft import block,splits
from precision_policy import OLD_T

class JointEdit(nn.Module):
    def __init__(self):
        super().__init__()
        self.asset=block(34,48,24,.17)
        self.ctx=block(48+4*24,80,48,.23)
        self.op=nn.Linear(48,5)
        self.size=nn.Linear(48,4*11)
        self.edit_emb=nn.Embedding(4,12)
        self.size_emb=nn.Embedding(12,12)
        self.keeper=block(72,40,12,.15)
        self.member=block(24+48+24,48,1,.17)
        self.register_buffer('sizes',torch.arange(1,12))
    def logits(self,x,g):
        x=x.float();g=g.float();held=x[:,:,1].bool();h=held.sum(1)
        e=self.asset(x)
        pooled=[e.mean(1),e.amax(1)]
        for mask in (held,~held):pooled.append((e*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))
        c=self.ctx(torch.cat([g,*pooled],1))
        z=self.op(c)
        # A no-op on a singleton cannot receive a true TRADE/reweight label.
        feasible_type=torch.stack([h>0,h>=2,h<11,h>=2,(h>=1)&(h<11)],1)
        op=torch.cat([z[:,:1]-1.5*(g[:,:1]-OLD_T).clamp(-4,4),z[:,1:]],1)
        op=op.masked_fill(~feasible_type,-1e4)
        n=self.sizes[None,:];hc=h[:,None]
        allowed=torch.stack([(n==hc)&(n>=2),n>hc,n<hc,(n<11)&(hc<11)],1)
        size=self.size(c).reshape(-1,4,11).masked_fill(~allowed,-1e4)
        return e,c,op,size,held
    def fields(self,x,e,c,held,op,n):
        h=held.sum(1)
        context=torch.cat([c,self.edit_emb(op),self.size_emb(n)],1)
        m=self.member(torch.cat([e,context[:,None].expand(-1,11,-1)],2)).squeeze(2)
        r=self.keeper(context)
        keep=torch.arange(12,device=x.device)[None]
        legal=(keep<=torch.minimum(h-1,n-1)[:,None])&(keep>=(n+h-11).clamp_min(0)[:,None])
        return m,r.masked_fill(~legal,-1e4)
    def predict(self,x,g):
        e,c,op,size,held=self.logits(x,g);h=held.sum(1)
        joint=op[:,1:].softmax(1)[:,:,None]*size.softmax(2)
        marginal=joint.sum(1);n=marginal.argmax(1)+1
        row=torch.arange(len(n),device=x.device)
        ed=joint[row,:,n-1].argmax(1)
        m,r=self.fields(x,e,c,held,ed,n)
        kept=torch.where(ed==3,r.argmax(1),torch.minimum(n,h))
        byrank=lambda z:z.argsort(1,descending=True).argsort(1)
        support=((byrank(m.masked_fill(~held,-1e4))<kept[:,None])&held)|((byrank(m.masked_fill(held,-1e4))<(n-kept)[:,None])&~held)
        assert (support.sum(1)==n).all()
        return 1-op.softmax(1)[:,0],support,joint[row,ed,n-1]
    def loss(self,d,ix):
        x=d['x'][ix];g=d['g'][ix];gold=d['gold'][ix];w=d['w'][ix]
        e,c,op,size,held=self.logits(x,g)
        go=gold[:,0]!=0;rows=torch.where(go)[0]
        t=w[go]>0;hrs=held[go];n=t.sum(1)
        add=(t&~hrs).any(1);drop=(~t&hrs).any(1)
        edit=add.long()+2*drop.long()
        labels=torch.zeros(len(ix),dtype=torch.long,device=x.device);labels[go]=edit+1
        action=F.cross_entropy(op,labels,reduction='none')
        m,r=self.fields(x[go],e[go],c[go],hrs,edit,n)
        ct=F.cross_entropy(size[rows,edit],n-1,reduction='none')
        retained=(t&hrs).sum(1)
        numloss=F.cross_entropy(r,retained,reduction='none')*(edit==3)
        # Membership loss only where the operation leaves a genuine choice.
        uncertain=((edit==1)[:,None]&~hrs)|((edit==2)[:,None]&hrs)|(edit==3)[:,None]
        per=F.binary_cross_entropy_with_logits(m,t.float(),reduction='none')
        member=(per*uncertain).sum(1)/uncertain.sum(1).clamp_min(1)
        fields=ct+numloss+1.6*member
        wt=d['ew'][ix][go]
        loss=action.mean()+(fields*wt).sum()/wt.sum().clamp_min(1)
        return loss,action.sum().detach(),fields.sum().detach(),go.sum()

def train():
    import numpy as np
    from reader import OUT as CORPUS
    torch.set_num_threads(1);torch.manual_seed(1321);torch.set_float32_matmul_precision('high')
    def cast(name):
        source=data(name);d={k:source[k] for k in ('x','g','gold','w')}
        if name=='validation':
            mask=splits(source);d={k:v[mask] for k,v in d.items()}
            d['ew']=torch.ones(len(d['g']),device='cuda')
        else:
            with np.load(CORPUS/'data'/name/'field_targets.npz') as zz:
                d['ew']=torch.as_tensor(zz['trade_code_weight'].flatten(),device='cuda').pow(.25)
            assert torch.equal(d['ew']>0,d['gold'][:,0]>0)
        return d
    main=cast('train');early=cast('pretrain');d={k:torch.cat([v,early[k]]) for k,v in main.items()}
    del main,early
    v=cast('validation');m=JointEdit().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.00045,weight_decay=.08)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00005);best=1e9
    with (HERE/'joint_loss.csv').open('w') as f:
        out=csv.writer(f);out.writerow(['epoch','train_action_type_ce','train_conditional_fields','val_action_type_ce','val_conditional_fields','score'])
        for ep in range(1,51):
            m.train();an=0.;sn=0.;dn=0.
            for ix in torch.randperm(len(d['g']),device='cuda').split(3072):
                loss,a,s,n=m.loss(d,ix);opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                an+=a;sn+=s;dn+=n
            sch.step();m.eval();av=0.;sv=0.;nv=0.
            with torch.no_grad():
                for ix in torch.arange(len(v['g']),device='cuda').split(3072):
                    _,a,s,n=m.loss(v,ix);av+=a;sv+=s;nv+=n
            av=float(av/len(v['g']));sv=float(sv/nv);crit=av+.40*sv
            row=[ep,float(an/len(d['g'])),float(sn/dn),av,sv,crit];out.writerow(row);f.flush()
            if crit<best:
                best=crit;torch.save(m.state_dict(),HERE/'joint.pt');write('joint_lock.json',dict(epoch=ep,loss=crit))
            if ep in (1,10,25,50):print(row,flush=True)
if __name__=='__main__':train()

