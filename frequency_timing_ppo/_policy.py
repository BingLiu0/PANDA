from collections import deque
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import json, math, os, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'conditional_policy'
os.environ['PORTFOLIO_PROJECT'] = os.environ['PANDA_PROJECT'] = str(BASE)
sys.path.insert(0, str((BASE / json.loads((BASE/'manifest.json').read_text())['entry']).parent))
from conditional_sft import ConditionalPolicy, resolve, groups
from sft_cache import features as native_features
from precision_policy import OLD_T
import teacher_policy
from networks import decode_keys
from generate import CODEC


def gpu(x, dtype=None):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


class HistoryStream:
    def __init__(self, policy, n):
        self.policy = policy
        self.nets = [policy.front.native, policy.front.second]
        self.no_action = gpu(np.zeros((n, 1), dtype=np.int64))
        self.no_code = gpu(np.zeros((n, 1, 3), dtype=np.int64))
        self.no_weight = gpu(np.zeros((n, 1, 11), dtype=np.float32))
        self.last = self.no_weight
        self.memory = [net.token(self.no_action+2, self.no_code, self.no_weight) for net in self.nets]
        self.ages = [torch.arange(i-1,-1,-1,device="cuda")[None] for i in range(1,65)]

    def predict(self, market, w, slot):
        m, w = market[:, None], w[:, None]
        age = self.ages[self.memory[0].shape[1]-1]
        phase = torch.full_like(w[...,0],slot/78.)
        with ExitStack() as stack:
            for net, feat, memory in zip(self.nets, [m, F.pad(m[...,:11],(0,m.shape[-1]-11))], self.memory):
                ctx = net.context(feat,w,self.last,memory,age,phase)
                stack.enter_context(patch.object(net,'sequence',return_value=ctx))
            score, go, key = self.policy.predict((m,w,self.no_action,self.no_code,self.no_weight))
        return score[:,0], go[:,0], key[:,0]

    def append(self,a,k,y):
        self.last = y[:,None]
        for i, net in enumerate(self.nets):
            token = net.token(a.long()[:,None],k[:,None],self.last)
            self.memory[i] = torch.cat([self.memory[i][:,-63:],token],dim=1)


class Stream(HistoryStream):
    def __init__(self,p,n):
        super().__init__(p,n)
        p.history=deque(maxlen=64)
        p.observations=deque(maxlen=65)
    def append(self,a,k,w):
        super().append(a,k,w)
        self.policy.history.append((a,k,w))


class Adapter:
    def __init__(self,arm):
        self.arm=arm
        if arm!='conditional':
            raise ValueError('Supported policy: conditional')
        self.model=ConditionalPolicy()
        self.parent=self.model
        self.teacher=self.parent.teacher
        self.core=self.teacher.old
        self.front=self.core.front
        self.old=self.core.old
        self.min_cut=min(self.parent.rule['gate']['thresholds'])
        assert self.teacher.rule['gate']['mix']==0
        self.index=0
        self.hist_dist=None

    def recent_features(self,core,batch,state):
        x,g,h,w=native_features(core,batch,state)
        if self.hist_dist is not None:
            dist,ks,ws=self.hist_dist
            x[:,:,6:9]=ws.transpose(1,2)
            x[:,:,9:12]=(ws.transpose(1,2)>0).to(x.dtype)
            g[:,2:5]=dist.float()/65
            h=ks
        mean=torch.stack([r[0][...,:11] for r in list(self.observations)[-6:]],1).mean(1)
        x[:,:10,23:34]=mean
        return x,g,h,w

    def predict(self,b):
        self.observations.append((b[0][:,0],b[1][:,0]))
        n=len(b[0]);slots=np.array([self.index%78]);self.core.set_grid(np.arange(n),slots)
        state=self.core.state(b)
        score=2*(state[0].float()-OLD_T)
        if bool((score>=self.min_cut).any()):
            h=self.history
            if h:
                acts,keys,ws=[torch.stack(v,1) for v in zip(*h)]
                age=torch.arange(len(h),0,-1,device=acts.device).expand_as(acts)
                dist,idx=torch.where(acts.bool(),age,65).topk(min(3,len(h)),dim=1,largest=False,sorted=True)
                rows=torch.arange(n,device=idx.device)[:,None]
                keys=torch.where((dist<=64)[:,:,None],keys[rows,idx],0)
                ws=torch.where((dist<=64)[:,:,None],ws[rows,idx],0)
                if len(h)<3:
                    pad=torch.nn.functional.pad
                    keys=pad(keys,(0,0,0,3-len(h)));ws=pad(ws,(0,0,0,3-len(h)));dist=pad(dist,(0,3-len(h)),value=65)
                self.hist_dist=(dist,keys,ws)
            else:self.hist_dist=None
            feats=self.recent_features(self.core,b,state)
            with patch.object(self.core,'set_grid',lambda *_:None),patch.object(self.core,'state',lambda _:state),patch.object(teacher_policy,'features',lambda *_:feats):
                go,key=self.model.predict(b)
        else:
            go=torch.zeros_like(b[2],dtype=torch.bool);key=torch.zeros_like(b[3])
        return score.reshape(n,1),go,key



def enable_fast_native_codes(model):
    # Keep the frozen SFT decoders and published count routing. Only gather
    # neural-decoder rows; singleton and pair codes are integer arithmetic.
    device=next(model.head.parameters()).device
    count_vectors=torch.eye(11,device=device)
    def make_codes(e,c,v,size,trained):
        pair=size==2
        singleton=torch.where(size==1,v["single"]+1,0)
        first=torch.where(pair,v["f"]+1+12*(v["s"]+1),singleton)
        second=torch.where(pair,v["byte"],0)
        code=torch.stack((first,second,torch.zeros_like(first)),dim=1).long()
        for mask,decoder in ((trained,model.head.native),(~trained & (size>=3),model.front.native)):
            rows=mask.nonzero(as_tuple=True)[0]
            if rows.numel():
                code[rows]=decoder._generate(e[rows],c[rows],count_logits_override=count_vectors[size[rows]-1])
        return code
    model.make_codes=make_codes


def parent_policy():
    parent=Adapter('conditional')
    parent.min_cut=-np.inf
    model=parent.model
    enable_fast_native_codes(model.teacher.old)
    thresholds=np.array(model.rule['gate']['thresholds'])
    def raw(batch):
        new, forced, logits, old=model.teacher.predict(batch,return_fields=True)
        current=batch[1].reshape(-1,11).cpu().numpy()
        key=resolve(new.cpu().numpy(),forced.cpu().numpy(),old.cpu().numpy(),model.rule['modes'])
        margin=logits.reshape(-1).cpu().numpy()-thresholds[groups(key,current)]
        parent.margin=margin.astype('f4')
        parent.reference_codes=key
        parent.reference_gate=margin>=0
        assert (key[:,0]>0).all()
        return tensor(parent.reference_gate).reshape(batch[2].shape),tensor(key).reshape(*batch[2].shape,3)
    model.predict=raw
    return parent


def tensor(x):
    return torch.as_tensor(x,device='cuda')


def decoded(keys):
    w=decode_keys(keys).astype(float)
    return w/w.sum(1,keepdims=True).clip(1e-30)


def same_target(previous, target):
    # Both the support (including cash) and every decoded weight must agree.
    # NaN marks a row with no prior fill. This is a numerical tolerance, not a drift band.
    return (((previous > 0) == (target > 0)) &
            (np.abs(previous - target) <= 1e-8)).all(axis=-1)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.asset=nn.Sequential(nn.Linear(18,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh())
        self.context=nn.Sequential(nn.Linear(16+32,64),nn.Tanh())
        self.gate=nn.Linear(64,2)
        self.count=nn.Linear(64,11)
        self.rank=nn.Sequential(nn.Linear(32+64+1,48),nn.Tanh(),nn.Linear(48,1))
        self.shape_context=nn.Linear(64+32+1,48)
        self.previous=nn.Embedding(256,48)
        self.stage=nn.Embedding(8,48)
        self.cell=nn.GRUCell(48,48)
        self.digit=nn.Linear(48,256)
        self.critic=nn.Sequential(nn.Linear(14,48),nn.Tanh(),nn.Linear(48,1))
        for layer in (self.gate,self.count,self.rank[-1],self.digit,self.critic[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.register_buffer('rbase',12**torch.arange(11))
        self.register_buffer('dbase',256**torch.arange(4))
        self.register_buffer('stages',torch.tensor([0]+[CODEC.selection[n]['stages'] for n in range(1,12)]))
        equal=np.zeros((12,8),dtype=np.int64)
        for k in range(1,12):
            w=np.zeros(11);w[:k]=1/k
            _,digits=CODEC.parse(CODEC.encode(w),10);equal[k,:len(digits)]=digits
        self.register_buffer('equal',torch.tensor(equal))
    def unpack(self,key):
        ranks=(key[:,0,None]//self.rbase)%12
        digits=(key[:,1:,None]//self.dbase)%256
        return ranks,digits.flatten(1)
    def policy(self,local,glob,proposal,action=None,stochastic=False,keys_only=False):
        if keys_only and (action is not None or stochastic):
            raise ValueError("keys_only requires deterministic inference")
        rows=torch.arange(len(local),device=local.device)
        emb=self.asset(local)
        ctx=self.context(torch.cat([glob,emb.mean(1)],1))
        value=None if keys_only else self.critic(glob[:,:14]).squeeze(1)
        def draw(logits,observed):
            if keys_only:
                return logits.argmax(1),None,None
            dist=Categorical(logits=logits)
            a=observed if observed is not None else (dist.sample() if stochastic else logits.argmax(1))
            return a,dist.log_prob(a),dist.entropy()
        gt,ds=(None,None) if action is None else self.unpack(action)
        sorder,sdigits=self.unpack(proposal)
        nref=(sorder>0).sum(1)
        live=torch.ones(len(rows),dtype=torch.bool,device=rows.device)
        lp=ctx.new_zeros(len(rows)); entropy=lp.clone()
        key=torch.zeros_like(proposal)
        pos=rows[live]
        ctx=ctx[live];emb=emb[live];w=local[live,:,0]
        ref=sorder[live];rd=sdigits[live];nr=nref[live]
        seq=torch.arange(11,device=ctx.device)
        countprior=torch.where(nr>0,nr,(w>1.e-6).sum(1)).clamp(1,11)
        cl=self.count(ctx)-.75*(seq[None,:]+1-countprior[:,None]).abs()
        count,pl,ent=draw(cl,None if gt is None else (gt[live]>0).sum(1)-1)
        count=count+1
        rankbias=((ref[:,:,None]==(seq+1)[None,None,:])*(4.8-.30*seq)[None,:,None]).sum(1)
        rl=self.rank(torch.cat([emb,ctx[:,None].expand(-1,11,-1),count[:,None,None].expand(-1,11,1)/11],2)).squeeze(2)
        rl=rl+rankbias
        if gt is not None:
            required=gt[live]
            # Complete the unused suffix with a stable permutation; only the active prefix is scored.
            priority=((required[:,:,None]==(seq+1)[None,None,:])*(11-seq)[None,:,None]).sum(1)
            perm=priority.argsort(dim=1,descending=True,stable=True)
        elif stochastic:
            noise=-torch.empty_like(rl).exponential_().log()
            perm=(rl+noise).argsort(1,descending=True)
        else:perm=rl.argsort(dim=1,descending=True,stable=True)
        active=seq[None,:]<count[:,None]
        if not keys_only:
            ordered=rl.gather(1,perm)
            denom=ordered.flip([1]).logcumsumexp(1).flip([1])
            pl=pl+((ordered-denom)*active).sum(1)
            prob=(ordered-ordered.amax(1,keepdim=True)).exp()
            tail=lambda t:t.flip([1]).cumsum(1).flip([1])
            ent=ent+((denom-tail(prob*ordered)/tail(prob).clamp_min(1.e-24))*active).sum(1)
        order=(perm+1)*active
        key[pos,0]=(order*self.rbase).sum(1)
        # Condition shape logits on the ordered constituents, count and preceding RVQ digits.
        scale=active/(1+seq)
        ranked_emb=emb.gather(1,perm[:,:,None].expand(-1,-1,32))
        summary=(ranked_emb*scale[:,:,None]).sum(1)/scale.sum(1,keepdim=True)
        h=torch.tanh(self.shape_context(torch.cat([ctx,summary,count[:,None]/11],1)))
        refdigits=torch.where((order==ref).all(1)[:,None],rd,self.equal[count])
        limit=self.stages[count]; prev=torch.zeros_like(h)
        for j in range(int(limit.max())):
            valid=limit>j
            h=self.cell(self.stage.weight[j]+prev,h)
            logits=self.digit(h).scatter_add(1,refdigits[:,j,None],torch.full_like(h[:,:1],5.5))
            digit,dp,de=draw(logits,None if ds is None else ds[live,j])
            key[pos,1+j//4]+=(digit*valid)*self.dbase[j%4]
            if not keys_only:
                pl=pl+dp*valid;ent=ent+de*valid
            prev=self.previous(digit)
        if keys_only:
            return key,None,None,None
        lp=lp.index_add(0,pos,pl);entropy=entropy.index_add(0,pos,ent)
        return key,lp,entropy,value


@torch.no_grad()
def inputs(parent,b,annual,remaining,year_fraction):
    market,w,action,keys,targets=b
    batch,steps=action.shape
    parent.model.predict(b)  # Exposes the base proposal for both action branches.
    ref=tensor(parent.reference_codes.copy()).long()
    margin=tensor(parent.margin.copy())
    raw=market[...,:17]
    loc=torch.cat((w.unsqueeze(-1),F.pad(raw,(0,0,0,1)).clamp(-6,6)),-1).reshape(-1,11,18)
    now=w.reshape(-1,11)
    clock=torch.arange(steps,device=w.device)[None].expand(batch,-1)/77
    ann=annual[:,None].expand_as(action);cal=year_fraction[:,None].expand_as(action)
    counts=(ref[:,0,None]//(12**torch.arange(11,device=w.device))%12>0).sum(1)
    g=torch.stack([ann.log1p()/7,remaining.log1p()/7,remaining/ann.clamp_min(1),cal,clock,
                   (remaining>0).float(),(ann-remaining).log1p()/7,remaining/(252*(1-cal)).clamp_min(1),
                   now.max(1).values.view_as(action),now[:,-1].view_as(action),
                   (now>0).sum(1).view_as(action)/11,counts.view_as(action)/11,
                   market[...,0].mean(-1),market[...,0].std(-1),
                   margin.reshape_as(action).clamp(-10,10)/10,(margin>=0).reshape_as(action)],-1).flatten(0,1)
    return loc,g.clamp(-10,10),ref


class FrequencyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.generator=Generator()
        self.action=nn.Sequential(nn.Linear(16+18*2,96),nn.SiLU(),nn.LayerNorm(96),
                                  nn.Dropout(.12),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def logits(self,l,g):
        return self.action(torch.cat((g,l.mean(1),l.amax(1)),1)).flatten()


def yearpart(dates):
    date=np.asarray(dates,dtype='datetime64[D]')
    y=date.astype('datetime64[Y]')
    return (date-y.astype('datetime64[D]')).astype(float)/((y+1).astype('datetime64[D]')-y.astype('datetime64[D]')).astype(float)


class Timing(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(33,48),nn.Tanh(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return .35+4*torch.tanh(self.net(x).squeeze(-1))


class Gate(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode;self.old=Timing()
        self.delta=nn.Sequential(nn.Linear(33,32),nn.Tanh(),nn.Linear(32,2))
        nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
    def forward(self,x):
        old=self.old(x);near=x[:,18]<0
        if self.mode=='locked':return torch.where(near,torch.full_like(old,-20),old)
        if self.mode=='wide':return old
        delta=self.delta(x).gather(1,near.long()[:,None])[:,0]
        score=old - 2*near.float()+4*torch.tanh(delta)
        return torch.where(near,torch.full_like(score,-20),score) if self.mode=='original_only' else score


def proposal(parent,stream,market_dev,market,w,g,t,led):
    margin,sg,sk=parent.propose(stream,market_dev,tensor(w.astype('f4')),t,led)
    go=sg.cpu().numpy()
    key=sk.cpu().numpy()
    target=w.copy()
    if go.any():target[go]=decoded(key[go])
    valid=go & ~same_target(led.last_filled_target,target)
    # All inputs below are visible before the trade, including delayed market features.
    diff=target-w
    rem=led.annual-led.trades
    left=1-yearpart(led.m['dates'][led.day+t//78])
    state=np.column_stack([g[:,:4],np.log1p(led.annual)/7,np.log1p(np.maximum(rem,0))/7,
        np.log1p(np.maximum(-rem,0))/7,rem/np.maximum(led.annual,1),left,
        np.clip(rem/np.maximum(252*left,1),-2,2),np.full(len(w),t%78/77),
        w[:,-1],target[:,-1],w.max(1),target.max(1),np.abs(diff[:,:10]).sum(1),
        (target>0).sum(1)/11,(w>0).sum(1)/11,margin.cpu().numpy()/5])
    select=[0,1,2,3,4,6,8,11,12,13,14,15,16,17]
    exposure=np.einsum('ni,nif->nf',diff[:,:10],np.clip(market[:,:,select],-6,6))
    x=np.clip(np.column_stack([state,exposure]),-8,8).astype('f4')
    assert x.shape==(len(w),33) and np.isfinite(x).all()
    return x,valid,key,target


class ProposalModel:
    def __init__(self):
        checkpoint = torch.load(ROOT/'sft.pt', weights_only=True, map_location='cpu')
        self.base = parent_policy()
        self.head = FrequencyPolicy().cuda().eval()
        self.head.load_state_dict(checkpoint['model'], strict=True)
        cut = float(checkpoint['threshold'])
        self.logit_threshold = math.log(cut / (1-cut))
        self.threshold = 1 / (1+math.exp(1-self.logit_threshold))
        self.captured = SimpleNamespace(model=SimpleNamespace(predict=lambda batch: None))

    @torch.inference_mode()
    def propose(self,stream,market,w,t,ledger):
        slot=t%78;self.base.index=t
        stream.predict(market,w,slot)
        self.captured.reference_codes=self.base.reference_codes
        self.captured.margin=self.base.margin
        dates=ledger.m['dates'][ledger.day+t//78].astype('datetime64[D]')
        yr=dates.astype('datetime64[Y]')
        cal=(dates-yr.astype('datetime64[D]')).astype(float)/((yr+1).astype('datetime64[D]')-yr.astype('datetime64[D]')).astype(float)
        budget=tensor(ledger.annual.astype('f4'))
        remaining=tensor(np.maximum(0,ledger.annual-ledger.trades).astype('f4'))
        loc,g,ref=inputs(self.captured,(market[:,None],w[:,None],stream.no_action,stream.no_code,stream.no_weight),
                                   budget,remaining[:,None],tensor(cal.astype('f4')))
        g[:,4]=slot/77
        loc=loc.half().float();g=g.half().float()
        logit=self.head.logits(loc,g);go=logit.sigmoid()>=self.threshold
        key=torch.zeros_like(ref)
        if go.any():key[go]=self.head.generator.policy(loc[go],g[go],ref[go],keys_only=True)[0]
        return logit-self.logit_threshold,go,key
