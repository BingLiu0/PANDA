import sys
import importlib.util,json
from envs import *
spec=importlib.util.spec_from_file_location('scenario_replay',ROOT/'replay.py')
replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay);Policy=replay.Policy
from head import fields
from nohistory import capture_empty
def experiment_metrics():
    s=importlib.util.spec_from_file_location('scenario_experiment',ROOT/'train.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def paper_loss_diagnostics(arm):
    e=experiment_metrics();d=e.cache('test');model=Policy(arm).head
    if arm=='B0':
        raw=torch.load(ROOT/'data/empty_test.pt',mmap=True,weights_only=True);d=raw
    totals=np.zeros(8);bins=np.zeros((10,3));errors=[]
    for ix in torch.arange(len(d['count'])).split(32):
        r=e.sample(d,ix);st,ss,j,h,x=model.encode(r);pr=1-st.softmax(1)[:,0];n,one,pid,rev,bt=fields(r)
        pair=(n==2).nonzero().flatten();o,p=model.conditional(r,h,x,pair,pid[pair],rev[pair]);b=p[0].argmax(1)
        er=(model.centers[b]-model.centers[bt[pair]]).abs();errors.append(er.cpu().numpy())
        vals=[len(n),((pr-(n>0).float())**2).sum(),len(pair),(j[pair].argmax(1)==pid[pair]).sum(),(o.argmax(1)==rev[pair]).sum(),(b==bt[pair]).sum(),(p[0].topk(5).indices==bt[pair,None]).any(1).sum(),er.sum()]
        totals+=np.array([float(v) for v in vals])
        v=pr.cpu().numpy();go=(n>0).cpu().numpy();np.add.at(bins,np.minimum(9,(v*10).astype(int)),np.stack([np.ones_like(v),v,go],1))
    k,bs,c,*vs=totals;return dict(action_brier=bs/k,ece=np.abs(bins[:,1]-bins[:,2]).sum()/k,pair_count=int(c),
        gold_size_pair_support=vs[0]/c,gold_pair_orientation=vs[1]/c,gold_order_byte=vs[2]/c,gold_order_byte_top5=vs[3]/c,weight_mae=vs[4]/c,weight_median=float(np.median(np.concatenate(errors))))
@torch.inference_mode()
def main(arm):
    model=Policy(arm);folder=ROOT/arm
    if arm!='A':write(f'{arm}/field_diagnostic.json',paper_loss_diagnostics(arm))
    root=ROOT/'data';ids=np.load(root/'fresh/index.npy');market=torch.from_numpy(np.load(root/'fresh_features/pretrain/market_features.npy')).cuda()
    stats=[];days=[]
    for i,g in enumerate(ids):
        with np.load(root/'fresh'/f'{g:04d}.npz') as z:
            w,a,k,y=[torch.from_numpy(z[s]).cuda() for s in ('w','a','key','target')]
            mk=market[i:i+1].expand(len(w),-1,-1,-1);batch=(mk,w,a.long(),k,y)
            if arm=='B0':
                from head import predict
                feats=capture_empty(model.front,batch);r={s:(v.half() if s in ('asset','glob') else v).flatten(0,1) for s,v in feats.items()};score,kind,key=predict(model.head,r)
                go=(score>=model.th).reshape_as(a);pred=key.reshape_as(k);size=kind.reshape_as(a)
            else:
                _,go,pred=model.predict(batch);size=model.front.native.fields(pred)[1]
            n=model.front.native.fields(k)[1];hit=(k==pred).all(-1)&go
            stats.append([a.numel(),int((go==a).sum()),int((n==1).sum()),int((n==2).sum()),int((hit&(size==1)&(n==1)).sum()),int((hit&(size==2)&(n==2)).sum()),int((go&a).sum()),int(go.sum()),int(a.sum())]);days.append(int(z['day']))
    z=np.array(stats);dd=np.array(days);dates=np.unique(dd);cnt=np.stack([z[dd==d].sum(0) for d in dates]);c=cnt.sum(0);rep=cnt[np.random.default_rng(735).integers(len(cnt),size=(1000,len(cnt)))].sum(1)
    def metrics(t):
        p,h,s,d,i,j,tp,pr,ac=t;return dict(action=h/p,simple=(i+j)/(s+d),single=i/s,pair=j/d,precision=tp/pr if pr else 0,recall=tp/ac)
    vv=[metrics(t) for t in rep];m=metrics(c);result=dict(metrics=m,counts=c.tolist(),ci95={k:np.quantile([x[k] for x in vv],[.025,.975]).tolist() for k in m},dates=len(cnt))
    np.savez(folder/'fresh_dates.npz',days=dates,counts=cnt);write(f'{arm}/fresh.json',result)
if __name__=='__main__':main(sys.argv[1])
