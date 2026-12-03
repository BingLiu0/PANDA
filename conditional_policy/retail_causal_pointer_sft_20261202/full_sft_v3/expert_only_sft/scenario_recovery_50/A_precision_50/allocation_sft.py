"""Conditional allocation SFT shared by all support sizes (direct native codebook digits)."""
from pathlib import Path
import csv,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from components import FrozenA,dense,anneal,load_pt
from all_counts import DIR,read

AD=DIR/"allocation"
AD.mkdir(exist_ok=True)

class Allocation(nn.Module):
    def __init__(self,native):
        super().__init__()
        self.width=native.width
        for name in ("books","stages","scale","square_root","pow12","pow256"):
            self.register_buffer(name,getattr(native,name).detach().clone(),persistent=False)
        self.local=dense(self.width+5,64,32)
        self.ctx=dense(self.width+32+11,64,32)
        self.scores=dense(64,48,4)
        self.mix=dense(32,48,4)
        self.temp=nn.Parameter(torch.zeros(12,8))

    def forward(self,e,c,support):
        cur=c[:,self.width+7:self.width+18].float()
        n=support.sum(1)
        history=c[:,self.width+18:].reshape(-1,6,20)
        order=history[:,:,:11].long();valid=history[:,:,-1]<=64
        membership=((F.one_hot((order-1).clamp(0,10),11).bool()&(order[:,:,:,None]>0)).any(2)&valid[:,:,None])
        recent=membership[:,0].float()
        denom=cur.masked_fill(~support,0).sum(1,keepdim=True)
        projected=cur/denom.clamp_min(1e-6)
        local=self.local(torch.cat([e.float(),torch.stack([cur,projected.clamp(0,1),support.float(),recent,
                                    membership.float().mean(1)],2)],2))
        ctx=self.ctx(torch.cat([c[:,:self.width].float(),(local*support[:,:,None]).sum(1)/n[:,None],cur.sort(descending=True).values],1))
        logits=self.scores(torch.cat([local,ctx[:,None].expand(-1,11,-1)],2))
        # Each component is a feasible allocation on the selected support:
        # learned allocation; tilt the current allocation; redistribute residual
        # cash/missing holdings; or perturb an equal-weight starting point.
        alpha=logits[:,:,0].masked_fill(~support,-1e4).softmax(1)
        anchors=torch.stack([alpha,(cur.clamp_min(.001).log()+logits[:,:,1]).masked_fill(~support,-1e4).softmax(1),
                             cur*support+(1-denom).clamp_min(0)*logits[:,:,2].masked_fill(~support,-1e4).softmax(1),
                             (.35*logits[:,:,3]).masked_fill(~support,-1e4).softmax(1)],2)
        w=(anchors*self.mix(ctx).softmax(1)[:,None,:]).sum(2)*support
        return w/w.sum(1,keepdim=True).clamp_min(1e-8)

    def stages_predict(self,weight,n,order,gold=None):
        active=order>0
        # Sort the predicted masses along the field order; during teacher forcing
        # the loss on original asset positions independently supervises orientation.
        sorted_w=weight.sort(1,descending=True).values*active
        residual=torch.where(self.square_root[n,None],sorted_w.clamp_min(1e-12).sqrt()*active,sorted_w)
        digits=torch.zeros((len(n),8),device=n.device,dtype=torch.long)
        loss=residual.new_zeros(len(n))
        rows=torch.arange(len(n),device=n.device)
        for j in range(int(self.stages[n].max())):
            bank=self.books[n,j]
            diff=2*torch.bmm(bank,residual[:,:,None]).squeeze(2)-bank.square().sum(2)
            temp=self.scale[n,j].clamp_min(1e-8)*(.004+.12*self.temp[n,j].sigmoid())
            logits=(diff-diff.amax(1,keepdim=True))/temp[:,None]
            idx=logits.argmax(1) if gold is None else gold[:,j]
            exists=self.stages[n]>j
            if gold is not None:
                loss+=F.cross_entropy(logits.clamp_min(-24.),idx,reduction="none")*exists
            digits[:,j]=idx*exists
            residual=residual-bank[rows,idx].detach()*exists[:,None]
        return digits,loss/self.stages[n].clamp_min(1)

    def generate(self,e,c,key):
        order=key[:,0,None]//self.pow12%12
        support=(F.one_hot((order-1).clamp(0,10),11).bool()&(order[:,:,None]>0)).any(1)
        n=support.sum(1);w=self(e,c,support)
        order=(w.masked_fill(~support,-1).argsort(dim=1,descending=True,stable=True)+1)*(torch.arange(11,device=e.device)<n[:,None])
        byte,_=self.stages_predict(w,n,order)
        return torch.stack([(order*self.pow12).sum(1),(byte[:,:4]*self.pow256).sum(1),(byte[:,4:]*self.pow256).sum(1)],1)

def train():
    torch.set_num_threads(1);torch.manual_seed(73043)
    native=FrozenA().policy.front.native
    model=Allocation(native).cuda()
    d,v=read("train"),read("validation")
    freq=torch.tensor(json.loads((DIR/"training.json").read_text())["class_weights"],device="cuda")
    for m in [d,v]:
        m["order"],m["n"],m["digits"]=native.fields(m["key"])
    days=v["day"].unique().sort().values
    vi=torch.where((v["day"]<days[len(days)//2])&(v["n"]>1))[0]
    ti=torch.where(d["n"]>1)[0]
    def calc(m,ix):
        y=m["w"][ix];n=m["n"][ix];w=model(m["e"][ix],m["c"][ix],y>0)
        _,ce=model.stages_predict(w,n,m["order"][ix],m["digits"][ix])
        tv=.5*(w-y).abs().sum(1)
        # Portfolio weight error is the principal objective, normalized native
        # stage CE and relative asset weights also supervise code generation.
        loss=4*tv+.18*ce-.40*(y*w.clamp_min(1e-8).log()).sum(1)
        return (loss*freq[n]).sum()/freq[n].sum(),tv
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.04)
    best=float("inf")
    with (AD/"loss.csv").open("w") as fp:
        table=csv.writer(fp);table.writerow(["epoch","training","val_macro_weight_tv"])
        for ep in range(1,51):
            model.train();anneal(opt,ep,.0005);total=0.
            for idx in ti[torch.randperm(len(ti),device="cuda")].split(1024):
                loss,_=calc(d,idx);opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=loss.detach()*len(idx)
            model.eval();s=torch.zeros(12,device="cuda");num=torch.zeros_like(s)
            with torch.no_grad():
                for ix in vi.split(1024):
                    _,err=calc(v,ix);n=v["n"][ix];s.scatter_add_(0,n,err);num+=torch.bincount(n,minlength=12)
            macro=float((s[num>0]/num[num>0]).mean())
            table.writerow([ep,float(total/len(ti)),macro]);fp.flush()
            if macro<best:
                best=macro;torch.save(model.state_dict(),AD/"best.pt")
                (AD/"epoch.json").write_text(json.dumps(dict(epoch=ep,macro_weight_tv=best)))
            if ep in (1,25,50):print(ep,float(total/len(ti)),macro,flush=True)
def restore(native):
    model=Allocation(native).cuda().eval();model.load_state_dict(load_pt(AD/"best.pt"));return model
if __name__=="__main__":train()

