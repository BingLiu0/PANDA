"""Validate native field routing conditional on the model's own emitted count."""
import sys
import json
import numpy as np
import torch
from sft_cache import HERE,fit,write
from teacher_policy import TeacherPolicy
from joint_eval import count,gate_scores,benefit
from evaluate_sft import members,summary,paired
from full_policy import decoded

def resolve(codes,forced,base,modes):
    n=count(codes)
    sources=np.array(modes,dtype=object)[n-1]
    same=members(codes)==members(forced)
    return np.where((sources=='baseline')[:,None],base,np.where(((sources=='native')|((sources=='same')&same))[:,None],forced,codes))

def groups(code,current):
    w=decoded(code);held=current>0;s=w>0
    add=(s&~held).any(1);remove=(~s&held).any(1)
    return add.astype(int)+2*remove.astype(int)

@torch.inference_mode()
def read(split):
    torch.set_num_threads(1);ds=fit.open_native(split,fit.Tape());p=TeacherPolicy()
    dates=np.asarray(ds.account_days);selected=np.arange(len(ds))
    if split=='validation':
        days=np.unique(dates);selected=selected[dates>=days[len(days)//2]]
    parts={}
    for ix in torch.as_tensor(selected,device='cuda').split(24):
        b=ds.batch(ix);codes,forced,logit,base=p.predict(b,return_fields=True)
        for k,v in dict(code=codes,forced=forced,logit=logit,old=base,cur=b[1].reshape(-1,11),gold=b[3].reshape(-1,3)).items():
            parts.setdefault(k,[]).append(v.cpu().numpy())
    a={k:np.concatenate(v) for k,v in parts.items()};a['day']=np.repeat(dates[selected],78)
    assert np.array_equal(count(a['code']),count(a['forced']))
    return a

def lock():
    a=read('validation');gold=a['gold'];y=decoded(gold);tr=gold[:,0]>0;go=a['logit']>=0
    days=np.unique(a['day']);div=days[len(days)//2]
    n=count(a['code']);olds=members(a['code'])==members(a['forced'])
    choices={'native':a['forced'],'new':a['code'],'same':np.where(olds[:,None],a['forced'],a['code']),'baseline':a['old']}
    val={k:benefit(gold,c,go,y) for k,c in choices.items()}
    mode=[];stats=[]
    for j in range(1,12):
        take=(n==j)&tr&go
        if take.sum()<25:
            mode.append('new');stats.append(dict(count=j,points=int(take.sum())));continue
        def util(v,idx):return float((.70*v['exact'][idx]+.15*v['support'][idx]+.1*v['near'][idx]-.05*v['tv'][idx]).mean())
        scores={}
        for name,v in val.items():
            subs=[take&(a['day']<div),take&(a['day']>=div)]
            vals=[util(v,i) for i in subs if i.sum()>=8]
            scores[name]=.65*util(v,take)+.35*min(vals or [util(v,take)])
        pick=max(scores,key=scores.get);mode.append(pick);stats.append(dict(count=j,points=int(take.sum()),scores=scores))
    output=resolve(a['code'],a['forced'],a['old'],mode);op=groups(output,a['cur'])
    # Recalibrate the existing continuous action score on the same four observable proposed edits.
    # A shared threshold and one offset per edit. Require forward-validation accuracy and recall retention.
    ref=gate_scores(go,tr);margins=[-.24,-.12,-.06,0.,.06,.12,.24]
    def best_threshold(group):
        ix=op==group
        if ix.sum()<100:return 0.
        quality=[]
        for t in margins:
            pred=a['logit']>=t
            gains=[]
            for fold in (a['day']<div,a['day']>=div):
                new=go.copy();new[ix]=pred[ix]
                gains.append(gate_scores(new[fold],tr[fold])[2]-gate_scores(go[fold],tr[fold])[2])
            quality.append(.65*np.mean(gains)+.35*min(gains)-.0005*abs(t))
        return margins[int(np.argmax(quality))]
    offsets=np.array([best_threshold(j) for j in range(4)])
    options=[]
    for m in (0.,.5,1.):
        for t in np.arange(-.24,.241,.02).round(3):
            cut=m*offsets+t;pred=a['logit']>=cut[op]
            acc,rec,score=gate_scores(pred,tr)
            if acc>=ref[0]-.002 and rec>=ref[1]-.003:
                gain=min(gate_scores(pred[f],tr[f])[2]-gate_scores(go[f],tr[f])[2] for f in (a['day']<div,a['day']>=div))
                options.append(dict(thresholds=cut.tolist(),acc=acc,recall=rec,score=score+.3*gain))
    gate=max(options,key=lambda x:x['score'])
    write('conditional_selection.json',dict(modes=mode,by_predicted_count=stats,gate=gate,dates=len(days)))
    print(mode,gate,flush=True)

def apply(a,rule):
    output=resolve(a['code'],a['forced'],a['old'],rule['modes'])
    op=groups(output,a['cur'])
    go=a['logit']>=np.asarray(rule['gate']['thresholds'])[op]
    return output,go

class ConditionalPolicy:
    def __init__(self):
        self.teacher=TeacherPolicy();self.rule=json.loads((HERE/'conditional_selection.json').read_text())
    @torch.inference_mode()
    def predict(self,batch):
        new,forced,logit,old=self.teacher.predict(batch,return_fields=True)
        a={k:v.cpu().numpy() for k,v in dict(code=new,forced=forced,logit=logit,old=old,cur=batch[1].reshape(-1,11)).items()}
        key,go=apply(a,self.rule)
        return torch.as_tensor(go,device=new.device).reshape(batch[2].shape),torch.as_tensor(key*go[:,None],device=new.device).reshape(*batch[2].shape,3)

def test():
    a=read('test');rule=json.loads((HERE/'conditional_selection.json').read_text())
    key,go=apply(a,rule);orig=a['logit']>=0
    opts={'baseline':a['old']*orig[:,None],'prev_iteration':a['code']*orig[:,None],
          'native_given_predicted_count':a['forced']*orig[:,None],'fields_only':key*orig[:,None],
          'gate_only':a['old']*go[:,None],'final':key*go[:,None]}
    out={};e={}
    for name,code in opts.items():out[name],e[name]=summary(a,code)
    with np.load(HERE/'joint_test_final.npz') as ref:
        np.testing.assert_array_equal(opts['prev_iteration'],ref['pred'])
        np.testing.assert_array_equal(opts['baseline'],ref['baseline'])
    ci=paired(None,e['baseline'],e['final'],a['day'])
    write('conditional_test_results.json',dict(arms=out,delta_ci95=ci,config=rule))
    np.savez_compressed(HERE/'conditional_test_final.npz',gold=a['gold'],pred=opts['final'],baseline=opts['baseline'],day=a['day'])
    print(out['final']['stats'],flush=True)

if __name__=='__main__':{'lock':lock,'test':test}[sys.argv[1]]()

