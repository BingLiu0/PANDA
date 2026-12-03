import torch
from torch import nn
from torch.nn import functional as F
from envs import *
from specialist import mlp

class PortfolioHead(nn.Module):
    def __init__(self,ng,na,centers):
        super().__init__()
        pair=torch.triu_indices(11,11,offset=1)
        self.register_buffer('pairs',pair.T.contiguous())
        self.register_buffer('centers',centers.float())
        self.asset=mlp(na,48,32)
        self.context=mlp(ng+96,112,64)
        self.local=mlp(64+32,48,32)
        self.structure=nn.Linear(64,4)
        self.single=nn.Linear(32,1)
        self.pair_terms=nn.Linear(32,17)
        self.pair_gate=nn.Linear(64,16)
        self.orientation=mlp(64+64,64,2)
        self.byte_head=mlp(64+64,96,256)
        self.anchor=nn.Linear(64+64,6)

    def encode(self,r):
        loc=self.asset(r['asset'].float());w=r['asset'][...,0].float()
        x=self.context(torch.cat([r['glob'].float(),loc.mean(1),loc.amax(1),(loc*w[...,None]).sum(1)],1))
        h=self.local(torch.cat([loc,x[:,None].expand(-1,11,-1)],2))
        nat=r['native'].float()
        size=torch.stack([nat[:,1],nat[:,2],nat[:,3:].logsumexp(1)],1).log_softmax(1)
        prior=torch.cat([F.logsigmoid(-nat[:,:1]),F.logsigmoid(nat[:,:1])+size],1)
        st=self.structure(x)+prior
        s=self.single(h).squeeze(-1)
        z=self.pair_terms(h);a,b=self.pairs.T
        weight=self.pair_gate(x).tanh()
        joint=(z[:,a,:16]*z[:,b,:16]*weight[:,None]).sum(2)/4+z[:,a,16]+z[:,b,16]
        return st,s,joint,h,x

    def conditional(self,r,h,x,idx,pid,reverse=None):
        left,right=self.pairs[pid].T
        u,v=h[idx,left],h[idx,right]
        orient=self.orientation(torch.cat([x[idx],u,v],1))
        dirs=[reverse] if reverse is not None else [torch.zeros_like(left),torch.ones_like(left)]
        ys=[]
        for direction in dirs:
            f=direction.bool()
            first=torch.where(f,right,left);second=torch.where(f,left,right)
            ctx=torch.cat([x[idx],h[idx,first],h[idx,second]],1)
            base=self.byte_head(ctx).log_softmax(1);anchor=self.anchor(ctx)
            w=r['asset'][...,0].float();one=w[idx,first];two=w[idx,second]
            means=torch.stack([one/(one+two).clamp_min(1e-8),one,1-two],1).clamp(.5,1)
            dist=(means[...,None]-self.centers).abs()
            kernels=(-dist/(.001+.06*anchor[:,3:4,None].sigmoid())).log_softmax(2)
            comps=torch.cat([base[:,None],kernels],1)
            prior=torch.cat([anchor[:,4:5],anchor[:,:3]],1).log_softmax(1)
            ys.append((comps+prior[...,None]).logsumexp(1))
        return orient,ys

def fields(r):
    n=r['count'].long();a,b=(r['order'].long()-1).T
    lo=torch.minimum(a,b);hi=torch.maximum(a,b)
    pid=(lo*(21-lo)//2+hi-lo-1).clamp(0,54)
    return n.clamp(max=3),a.clamp(0,10),pid,(a>b).long(),r['byte'].long()

def aux_fields(token):
    packed=(token-12).clamp_min(0)
    n=torch.where(token==0,0,torch.where(token<=11,1,torch.where(token==28172,3,2)))
    return n,(token-1).clamp(0,10),(packed//512).clamp(0,54),(packed%512)//256,packed%256

def loss(m,r,auxiliary=False):
    st,s,pair,h,x=m.encode(r)
    n,one,pid,rev,byte=fields(r);seq=torch.arange(len(n),device=n.device)
    def supervised(t,ind):
        kind,single,p,direction,b=t
        losses=[F.cross_entropy(st[ind],kind)]
        for cls,logits,truth in ((1,s,single),(2,pair,p)):
            use=kind==cls
            if use.any():losses.append(F.cross_entropy(logits[ind[use]],truth[use]))
        use=kind==2
        if use.any():
            o,bp=m.conditional(r,h,x,ind[use],p[use],direction[use])
            losses.extend([F.cross_entropy(o,direction[use]),F.nll_loss(bp[0],b[use])])
        return sum(losses)
    hard=supervised((n,one,pid,rev,byte),seq);total=hard
    if auxiliary:
        sc=r['scenario'].long();eligible=sc[:,0]>=0
        if eligible.any():
            # Monte Carlo estimate of historical-scenario cross entropies. One uniform draw
            # per eligible state on each visit, never reweighted by distance or test results.
            pick=torch.randint(sc.shape[1],(len(n),),device=n.device)
            ind=seq[eligible];total=total+.5*supervised(aux_fields(sc[ind,pick[ind]]),ind)
        ix=seq[n==2]
        if len(ix):
            gold=pid[ix];o,bp=m.conditional(r,h,x,ix,gold)
            pred=(o.softmax(1)[...,None]*torch.stack(bp,1).exp()).flatten(1)
            coords=torch.cat([m.centers,1-m.centers]);pos=coords.argsort()
            # use scenario targets conditional on the same unordered pair, else original hard target
            tokens=sc[ix];pack=tokens-12
            match=(tokens>=12)&(tokens<28172)&(pack//512==gold[:,None])
            target=torch.zeros_like(pred).scatter_add_(1,pack.remainder(512),match.float())
            den=target.sum(1,keepdim=True)
            hard_weight=F.one_hot(256*rev[ix]+byte[ix],512).float()
            target=torch.where(den>0,target/den.clamp_min(1),hard_weight)
            geo=((pred[:,pos]-target[:,pos]).cumsum(1)[:,:-1].abs()*coords[pos].diff()).sum(1).mean()
            total=total+geo
    return total

@torch.no_grad()
def predict(m,r):
    st,s,p,h,x=m.encode(r);pid=p.argmax(1);ix=torch.arange(len(st),device=st.device)
    o,z=m.conditional(r,h,x,ix,pid)
    rev=o.argmax(1);a,b=m.pairs[pid].T
    code=torch.stack([torch.where(rev.bool(),b,a)+1+12*(torch.where(rev.bool(),a,b)+1),torch.stack(z,1)[ix,rev].argmax(1),torch.zeros_like(a)],1)
    # Conditional count, then deterministic original encoding. Complex fallback handled by live wrapper.
    kind=st[:,1:].argmax(1)+1
    key=torch.zeros_like(code);key[:,0]=s.argmax(1)+1;key=torch.where((kind==2)[:,None],code,key)
    score=st[:,1:].logsumexp(1)-st[:,0]
    return score,kind,key

def create(ng,na):
    from networks import decode_keys
    keys=np.column_stack([np.full(256,25),np.arange(256),np.zeros(256,int)])
    cen=decode_keys(keys)[:,0]
    return PortfolioHead(ng,na,torch.tensor(cen)).cuda()
