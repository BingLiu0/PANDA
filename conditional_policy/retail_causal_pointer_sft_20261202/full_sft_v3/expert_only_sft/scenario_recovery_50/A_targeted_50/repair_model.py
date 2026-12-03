"""Direct native-code SFT residuals over the locked A decoder."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from envs import OLD, fit, capture, torch, np
from inference import SelectedPortfolio
from torch import nn
from torch.nn import functional as F

def network(inputs, outputs, hidden=48):
    return nn.Sequential(nn.Linear(inputs,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(.15),nn.Linear(hidden,outputs))

def at(v, idx):
    return v[torch.arange(len(v),device=v.device),idx]

class FrozenA:
    def __init__(self):
        self.policy = SelectedPortfolio()
        self.old = self.policy.head
        self.spec = self.policy.plan
        assert self.spec['head']=='trajectory' and self.spec['gate']=='joint' and not any(self.spec['offsets'])
        assert self.spec['policy']['mode']=='specialist'

    def base(self,r):
        _,sz,ctx,h = self.old.encode(r)
        ptr=self.old.pointers(h).softmax(1)
        single=ptr[:,:,0].argmax(1)
        first=ptr[:,:,1].argmax(1)
        psecond=self.old.pointers(h,first).softmax(1)
        second=psecond.argmax(1)
        q=self.old.weights(r,ctx,h,first,second)
        c=sz.softmax(1)
        one=sz[:,0]+self.spec['policy']['bias']>=sz[:,1]
        p1=c[:,0]*ptr[:,:,0].amax(1)
        p2=c[:,1]*ptr[:,:,1].amax(1)*psecond.amax(1)*q.amax(1).exp()
        native=r['native'][:,0].float()
        score=native.clamp(-25,25).sigmoid()*(2+self.spec['beta']*torch.where(one,p1,p2))-1
        w=r['asset'][:,:,0].float()
        age=r['age'].float().clamp(1,65)/65
        vals=[native.clamp(-12,12),sz[:,1]-sz[:,0],p1,p2,q.amax(1).exp(),w[:,-1],(w>1e-7).float().sum(1)/11,w.square().sum(1)]
        valid_counts=torch.where(r['age']<=64,r['past_count'],0).float()/11
        x=torch.cat([ctx,torch.stack(vals,1),w.topk(3,dim=1).values,age,valid_counts],1)
        return x,score,one,single,first,second,q,ctx,h

    def pair(self,r,ctx,h,left,right):
        # 'left' defines the orientation to score. No target fields are used.
        w=r['asset'][:,:,0].float()
        a,b=at(w,left),at(w,right)
        q=self.old.weights(r,ctx,h,left,right)
        history=r['past_order'].long()-1
        direct=(history[:,:,0]==left[:,None])&(history[:,:,1]==right[:,None])
        reverse=(history[:,:,1]==left[:,None])&(history[:,:,0]==right[:,None])
        age=r['age'].long()
        valid=(direct|reverse)&(age<=64)&(r['past_count']==2)
        old_w=self.old.centers[r['past_byte'].long()]
        old_w=torch.where(direct,old_w,1-old_w)
        near=age.masked_fill(~valid,66).argmin(1)
        have=valid.any(1)
        cur=a/(a+b).clamp_min(1e-8)
        previous=torch.where(have,at(old_w,near),cur)
        old_mode=self.old.centers[q.argmax(1)]
        anchors=torch.stack([cur,a,1-b,previous,old_mode],1).clamp(.5,1)
        local=r['asset'].float()
        ptr=self.old.pointers(h)[:,:,1]
        cond=self.old.pointers(h,left).log_softmax(1)
        vals=torch.stack([a,b,cur,previous,have.float(),at(age,near).float()/65,(left==10).float(),(right==10).float(),
                          at(ptr,left)-at(ptr,right),at(cond,right),q.amax(1),old_mode],1)
        x=torch.cat([ctx,vals,at(local,left)[:,-2:],at(local,right)[:,-2:]],1)
        return x,anchors,q

class Repair(nn.Module):
    def __init__(self,route_dim,pair_dim,centers,stable):
        super().__init__()
        self.register_buffer('centers',centers.clone())
        self.register_buffer('stable',stable.clone())
        self.route=network(route_dim,2)
        self.orient=network(pair_dim,1)
        self.mix=network(pair_dim,16)
        nn.init.zeros_(self.route[-1].bias)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        self.mix[-1].bias.data[0]=2.

    def weight(self,x,anchors,old):
        params=self.mix(x.float())
        shifts=.025*params[:,6:11].tanh()
        centers=(anchors.float()+shifts).clamp(.5,1.)
        scales=.00035+.035*params[:,11:16].sigmoid()
        logits=-(self.centers[None,None]-centers[:,:,None]).abs()/scales[:,:,None]
        kernels=logits.masked_fill(~self.stable,-1e4).log_softmax(-1)
        components=torch.cat([old.float().log_softmax(1)[:,None],kernels],1)
        return (components+params[:,:6].log_softmax(1)[:,:,None]).logsumexp(1)

def cache(name):
    path=HERE.parent/'data/forward.pt' if name=='forward' else OLD/f'{name}.cache.pt'
    return torch.load(path,map_location='cpu',weights_only=True,mmap=True)

@torch.inference_mode()
def prepare(name):
    a=FrozenA();data=cache(name);training=name=='train'; parts={}
    def add(k,v):parts.setdefault(k,[]).append(v.detach().cpu())
    for ids in torch.arange(len(data['count'])).split(16):
        r={k:v[ids].flatten(0,1).cuda() for k,v in data.items() if k!='days'}
        x,score,one,s,f,s2,old,ctx,h=a.base(r)
        n=r['count'].long()
        add('x',x.half());add('score',score);add('old_one',one);add('single',s.byte())
        add('old_first',f.byte());add('old_second',s2.byte());add('old_byte',old.argmax(1).byte())
        add('n',n.byte());add('order',r['order']);add('byte',r['byte'])
        for prefix,indices,lft,rgt in [('gold',torch.where(n==2)[0],None,None),('pred',None,f,s2)]:
            if training and prefix=='pred':continue
            if prefix=='gold':
                sub={k:v[indices] for k,v in r.items()};c=ctx[indices];hh=h[indices]
                lft,rgt=(sub['order'].long()-1).sort(1).values.T
            else:
                sub=r;c=ctx;hh=h
                lft,rgt=torch.minimum(f,s2),torch.maximum(f,s2)
            for j,(left,right) in enumerate(((lft,rgt),(rgt,lft))):
                px,anc,q=a.pair(sub,c,hh,left,right)
                add(f'{prefix}_x{j}',px.half());add(f'{prefix}_anc{j}',anc)
                add(f'{prefix}_q{j}',q.half());add(f'{prefix}_arg{j}',q.argmax(1).byte())
    out={k:torch.cat(v) for k,v in parts.items()}
    out['days']=data['days'].repeat_interleave(data['count'].shape[1])
    out['centers']=a.old.centers.cpu();out['stable']=a.old.stable_code.cpu()
    torch.save(out,HERE/f'{name}.pt')
    print('prepared',name,len(out['x']),flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]: prepare(split)
