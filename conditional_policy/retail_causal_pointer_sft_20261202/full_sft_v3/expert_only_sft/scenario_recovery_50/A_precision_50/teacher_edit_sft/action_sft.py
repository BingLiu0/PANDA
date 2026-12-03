"""Action SFT conditions on changes in visible evidence and strictly past trade timing."""
import csv
import torch
from torch import nn
from torch.nn import functional as F
from structure_sft import block,splits
from sft_cache import HERE, data, write
from precision_policy import OLD_T

def design(d):
    x=d['x'].float();g=d['g'].float();w=d['cur'];score=d['score'].float()
    raw=x[:,:,12:23];mom=raw-x[:,:,23:34]
    features=[g,raw[:,:10].mean(1),raw[:,:10].std(1),(w[:,:,None]*raw).sum(1),
              (w[:,:,None]*mom).sum(1),mom[:,:10].abs().mean(1)]
    for j in range(3):
        past=x[:,:,6+j];features.extend([(w-past).abs().sum(1,keepdim=True),
                    ((w>0)!=(past>0)).sum(1,keepdim=True).float()/11])
    # Compare observations within one trajectory; never read a future row or another account.
    v=torch.cat([score[:,None].clamp(-5,5),g[:,2:5],g[:,6:17],raw[:,:10].mean(1)],1)
    b=v.reshape(-1,78,v.shape[-1])
    for delay in (1,3,12):
        prior=b[:,(torch.arange(78,device=x.device)-delay).clamp_min(0)].reshape_as(v)
        features.append(v-prior)
    return torch.cat(features,1).half()

class Action(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.correction=block(dim,64,1,.28)
        nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)
    def forward(self,x,score):
        return 2*(score.float()-OLD_T).clamp(-4,4)+self.correction(x.float()).flatten()

def train():
    torch.manual_seed(1308);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    def collect(split):
        d=data(split);return design(d),d['score'],(d['gold'][:,0]!=0).float(),splits(d) if split=='validation' else None
    x,score,y,_=collect('train');v,vs,vy,mask=collect('validation')
    v,vs,vy=v[mask],vs[mask],vy[mask]
    model=Action(x.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.06)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00004);best=1e9
    with (HERE/'gate_loss.csv').open('w') as f:
        out=csv.writer(f);out.writerow(['epoch','train_bce','val_bce'])
        for ep in range(1,51):
            model.train();total=0.
            for idx in torch.randperm(len(x),device='cuda').split(3072):
                logits=model(x[idx],score[idx]);loss=F.binary_cross_entropy_with_logits(logits,y[idx])
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                total=total+loss.detach()*len(idx)
            sch.step();model.eval()
            with torch.no_grad():
                p=torch.cat([model(v[i:i+4096],vs[i:i+4096]) for i in range(0,len(v),4096)])
                val=float(F.binary_cross_entropy_with_logits(p,vy))
            row=[ep,float(total/len(x)),val];out.writerow(row);f.flush()
            if val<best:
                best=val;torch.save(model.state_dict(),HERE/'gate.pt');write('gate_lock.json',dict(epoch=ep,bce=best))
            if ep in (1,10,25,50):print(row,flush=True)

if __name__=='__main__':train()

