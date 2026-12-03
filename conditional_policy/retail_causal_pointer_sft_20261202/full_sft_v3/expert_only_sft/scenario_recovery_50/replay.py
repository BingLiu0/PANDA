"""Full natural rollouts, expert-prefix history intervention, and paired missed trades."""
import os,sys
from contextlib import ExitStack
from unittest.mock import patch
from envs import *
from head import create,predict
from networks import decode_keys
from dataset import post_fee
from build_expert import drift
from inference import SelectedPortfolio
torch.set_num_threads(1)

class Policy:
    def __init__(self,arm):
        self.arm=arm
        if arm=='A':
            self.old=SelectedPortfolio()
            assert self.old.plan['gate']=='joint' and not any(self.old.plan['offsets'])
            self.front=self.old.front
        else:
            self.front,_=load_policy(FRONT/'joint')
            ck=torch.load(ROOT/arm/'best.pt',weights_only=True)
            self.head=create(169,45).eval();self.head.load_state_dict(ck['state']);self.th=ck['threshold']
    def predict(self,batch):
        if self.arm=='A':
            score,go,code=self.old.sequence(*batch)
            return score,go,code
        d=capture(self.front,batch)
        for k in ('glob','asset'):d[k]=d[k].half()
        score,kind,key=predict(self.head,{k:v.flatten(0,1) for k,v in d.items()})
        go=score>=self.th;cx=(kind==3)&go
        if cx.any():
            e,c,x,b=self.front.inputs(batch);z=self.front.logits(x,b)[...,1:].flatten(0,1)[cx].clone();z[:,:2]=-1.e4
            key[cx]=self.front.native._generate(e.flatten(0,1)[cx],c.flatten(0,1)[cx],count_logits_override=z)
        sh=batch[1].shape[:2];return score.reshape(sh),go.reshape(sh),torch.where(go[:,None],key,0).reshape(*sh,3)
    def one(self,market,weights,hist,slot,empty=False):
        batch_size=len(weights);w=weights[:,None];m=market[:,None]
        a,k,y=hist
        if self.arm=='B0' or empty or slot==0:
            a=a[:,:0];k=k[:,:0];y=y[:,:0]
        a=torch.cat([torch.full((batch_size,1),2,device=w.device,dtype=torch.long),a],1)[:,-64:]
        k=torch.cat([torch.zeros((batch_size,1,3),device=w.device,dtype=torch.long),k],1)[:,-64:]
        y=torch.cat([torch.zeros_like(w),y],1)[:,-64:]
        age=torch.arange(a.shape[1]-1,-1,-1,device=w.device)[None]
        time=torch.full((batch_size,1),slot/78.,device=w.device)
        zp=torch.zeros_like(w);zk=torch.zeros_like(k[:,:1]);za=torch.zeros_like(a[:,:1])
        with ExitStack() as scope:
            for net,market_input in ((self.front.native,m),(self.front.second,torch.nn.functional.pad(m[...,:11],(0,m.shape[-1]-11)))):
                mem=net.token(a,k,y)
                ctx=net.context(market_input,w,y[:,-1:],mem,age,time)
                scope.enter_context(patch.object(net,'sequence',return_value=ctx))
            score,go,key=self.predict((m,w,za,zk,zp))
        return score[:,0],go[:,0],key[:,0]

@torch.inference_mode()
def integrity(policy,d):
    ids=torch.arange(12,device='cuda');batch=d.batch(ids)
    if policy.arm=='B0':
        from nohistory import capture_empty
        dd=capture_empty(policy.front,batch);rr={k:(v.half() if k in ('glob','asset') else v).flatten(0,1) for k,v in dd.items()}
        sc,_,_=predict(policy.head,rr);expected=sc.reshape_as(batch[2]);
        for t in (0,1,8,63,64,77):
            s,_,_=policy.one(batch[0][:,t],batch[1][:,t],tuple(v[:,:t] for v in batch[2:]),t);torch.testing.assert_close(s,expected[:,t],atol=3e-4,rtol=3e-4)
        return
    full=policy.predict(batch)
    for t in (0,1,8,63,64,77):
        s,a,k=policy.one(batch[0][:,t],batch[1][:,t],tuple(v[:,:t] for v in batch[2:]),t)
        if not torch.equal(a,full[1][:,t]) or not torch.equal(k,full[2][:,t]) or not torch.allclose(s,full[0][:,t],atol=3e-4,rtol=3e-4):
            raise ValueError(('stream parity',t,(s-full[0][:,t]).abs().max().item(),(k!=full[2][:,t]).any(1).sum().item()))

def plan(d):
    days=d.account_days;go=d.a.cpu().numpy();rng=np.random.default_rng(98031);ids=[];slots=[]
    for day in np.unique(days):
        pool=rng.permutation(np.flatnonzero(days==day));used=0
        for i in pool:
            # Only an actual expert TRADE is perturbed. At least six subsequent steps available.
            t=8+int(i%25);poss=np.flatnonzero(go[i,t:72])+t
            if len(poss):
                ids.append(i);slots.append(poss[0]);used+=1
            if used==3:break
    return np.array(ids),np.array(slots)

@torch.inference_mode()
def simulate(m,d,p,mode,ids,fork):
    n=len(ids);g=d.groups[ids];day=d.days[g];pool=d.pools[g];mk=d.market
    ia=torch.tensor(ids,device='cuda');old_a=d.a[ia].cpu().numpy().astype(bool);old_k=d.y[ia].cpu().numpy();initial=d.initial[ids]
    y=initial.astype(float).copy();nav=np.ones(n);peak=nav.copy();dd=np.zeros(n);fills=np.zeros(n,int)
    hist=[torch.zeros((n,78,*tail),dtype=dt,device='cuda') for tail,dt in [((),torch.long),((3,),torch.long),((11,),torch.float)]]
    actions=[];keys=[];effective=[];befores=[]
    for t in range(78):
        prev=p['bars'][day[:,None]-(t==0),(t-1)%78,pool,3].astype(float)
        obs=prev if not t else p['delayed'][day[:,None],t-1,pool]
        fill=p['fill'][day[:,None],t,pool].astype(float);close=p['bars'][day[:,None],t,pool,3]
        def mark(w,ratio):
            v=w*np.column_stack([ratio,np.ones(n)]);gross=v.sum(1);return v/gross[:,None],gross
        w,_=mark(y,obs/prev);ef,before=mark(y,fill/prev);nav*=before;peak=np.maximum(peak,nav);dd=np.maximum(dd,1-nav/peak)
        go=np.zeros(n,bool);key=np.zeros((n,3),'i8')
        for start in range(0,n,160):
            sl=slice(start,min(start+160,n))
            _,a,k=m.one(mk[g[sl],t],torch.tensor(w[sl],device='cuda',dtype=torch.float),tuple(v[sl,:t] for v in hist),t)
            go[sl],key[sl]=a.cpu().numpy(),k.cpu().numpy()
        if mode=='fork':
            teacher=t<fork;first=t==fork
            go[teacher]=old_a[teacher,t];key[teacher]=old_k[teacher,t]
            keep=first&(np.arange(n)%2==0);omit=first&~keep
            go[keep]=True;key[keep]=old_k[keep,t];go[omit]=False;key[omit]=0
        post=ef.copy()
        if go.any():
            unique,inv=np.unique(key[go],axis=0,return_inverse=True);ww=decode_keys(unique)[inv].astype(float)
            assert np.isfinite(ww).all() and ww.min()>=0 and np.allclose(ww.sum(1),1,atol=2e-6)
            ww/=ww.sum(1,keepdims=True);fee=post_fee(ef[go],ww);fills[go]+=(abs(fee[:,None]*ww[:,:10]-ef[go,:10]).sum(1)>1e-8)
            nav[go]*=fee;post[go]=ww
        hist[0][:,t]=torch.as_tensor(go,device='cuda');hist[1][:,t]=torch.as_tensor(key,device='cuda');hist[2][:,t]=torch.as_tensor(post,device='cuda')
        actions.append(go);keys.append(key);befores.append(ef);effective.append(post)
        y,after=mark(post,close/fill);nav*=after;peak=np.maximum(peak,nav);dd=np.maximum(dd,1-nav/peak)
    hold=(initial*np.column_stack([p['bars'][day[:,None],-1,pool,3].astype(float)/p['bars'][day[:,None]-1,-1,pool,3],np.ones(n)])).sum(1)-1
    if mode=='fork':
        assert np.array_equal(ids[::2],ids[1::2]);rows=np.arange(0,n,2)
        pre=np.stack(befores,1);np.testing.assert_allclose(pre[rows,fork[rows]],pre[rows+1,fork[rows]],atol=1e-10)
    return dict(ids=ids,group=g,day=day,fork=fork,a=np.stack(actions,1),k=np.stack(keys,1),ef=np.stack(befores,1),post=np.stack(effective,1),net=nav-1,hold=hold,mdd=dd,fills=fills)

@torch.inference_mode()
def masked(policy,d):
    total=[np.zeros(8,int),np.zeros(8,int)]
    for ids in torch.arange(len(d),device='cuda').split(64):
        batch=d.batch(ids);n0=policy.front.native.fields(batch[3])[1];n=len(ids);t=batch[1].shape[1]
        full=policy.predict(batch)
        # Collapse account and slot into a batch. Explicit START memory and original session time at every slot.
        markets=batch[0].flatten(0,1)[:,None];w=batch[1].flatten(0,1)[:,None]
        time=torch.arange(t,device=w.device).repeat(n)[:,None]/78
        za=torch.zeros((len(w),1),device=w.device,dtype=torch.long);zk=torch.zeros((len(w),1,3),device=w.device,dtype=torch.long);yw=torch.zeros_like(w)
        with ExitStack() as scope:
            for net,mi in ((policy.front.native,markets),(policy.front.second,torch.nn.functional.pad(markets[...,:11],(0,markets.shape[-1]-11)))):
                mem=net.token(za+2,zk,yw);ctx=net.context(mi,w,yw,mem,torch.zeros((1,1),device=w.device,dtype=torch.long),time)
                scope.enter_context(patch.object(net,'sequence',return_value=ctx))
            rem=policy.predict((markets,w,za,zk,yw))
        for acc,out in zip(total,[full,rem]):
            go=out[1].reshape(n,t);k=out[2].reshape(n,t,3);truth=batch[2].bool();same=go&(k==batch[3]).all(-1)
            acc+=np.asarray([truth.numel(),(go==truth).sum().item(),(n0==1).sum().item(),(n0==2).sum().item(),(same&(n0==1)).sum().item(),(same&(n0==2)).sum().item(),go.sum().item(),(go&truth).sum().item()])
    return {k:dict(zip(('points','action_hits','single','pair','single_hits','pair_hits','trade_predicted','tp'),map(int,v))) for k,v in zip(['full','start_only'],total)}

def main(arm):
    m=Policy(arm);tape=fit.Tape();folder=ROOT/arm;folder.mkdir(exist_ok=True)
    for split in ('validation','test'):
        d=fit.open_native(split,tape);integrity(m,d)
        for mode in (('fork',) if split=='validation' else ('natural','fork')):
            dest=folder/f'{split}_{mode}.npz'
            if dest.exists():continue
            if mode=='natural':ids=np.arange(len(d));f=np.full(len(d),-1)
            else:
                i,t=plan(d);ids=np.repeat(i,2);f=np.repeat(t,2)
            sim=simulate(m,d,tape.panel,mode,ids,f);np.savez_compressed(dest.with_suffix('.partial.npz'),**sim);os.replace(dest.with_suffix('.partial.npz'),dest)
            print(arm,split,mode,len(ids),'mean net',sim['net'].mean(),'mdd',sim['mdd'].mean(),flush=True)
        if m.arm!='B0' and split=='test' and not (folder/'masked.json').exists():
            fit.write(folder/'masked.json',masked(m,d))
if __name__=='__main__':main(sys.argv[1])
