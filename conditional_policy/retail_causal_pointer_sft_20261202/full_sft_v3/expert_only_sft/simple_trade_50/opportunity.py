"""Utility-sensitive binary action decision with the original autoregressive portfolio code."""
import argparse
import numpy as np
import torch
from common import ROOT,fit,read,validation_dates
from select_eval import restore_head,bins,offsets,oracle_stats,bootstrap
from train_simple import rows,cache,targets,details,outputs
from protocol import grade,ACTION_TARGET,SIMPLE_TARGET

@torch.inference_mode()
def confidence(model,r):
    g,sz,ctx,h=model.encode(r)
    ptr=model.pointers(h).softmax(1)
    u=ptr[...,0].amax(1)
    first=ptr[...,1].argmax(1)
    second=model.pointers(h,first).softmax(1)
    idx=second.argmax(1)
    q=model.weights(r,ctx,h,first,idx).exp()
    p=sz.softmax(-1)
    return g,sz,u*p[:,0],ptr[...,1].amax(1)*second.amax(1)*q.amax(1)*p[:,1]

@torch.inference_mode()
def heads(d,m):
    n=d['action'].shape;values=[]
    for ix in torch.arange(n[0],device='cuda').split(48):
        g,sz,c1,c2=confidence(m,rows(d,ix))
        values.append(torch.stack([c1,c2],-1).cpu().numpy())
    return np.concatenate(values).reshape(*n,2)

def score(base,cp,out,bias,beta):
    one=out[...,1]+bias>=out[...,2]
    c=np.where(one,cp[...,0],cp[...,1])
    # Vote TRADE when its predicted benefit outweighs its probability cost.
    p=1/(1+np.exp(-base.clip(-25,25)))
    return p*(2.+beta*c)-1.

def summaries(out,truth,allowed):
    # The portfolio is independent of the threshold. Sort once per gate and inspect all tied score boundaries.
    scores=out[...,0].ravel();a=truth[...,0].ravel().astype(bool)
    ix=np.argsort(-scores,kind='stable')
    co=scores[ix];end=np.r_[np.where(np.diff(co)!=0)[0],len(ix)-1]
    tp=a[ix].cumsum()[end];acc=(2*tp+(~a).sum()-end-1)/len(a)
    n=truth[...,1];sz=1+(out[...,2]>out[...,1]+allowed)
    h=((sz==1)&(n==1)&(out[...,4]+1==truth[...,3]))|((sz==2)&(n==2)&(out[...,5]+1==truth[...,3])&(out[...,6]+1==truth[...,4])&(out[...,7]==truth[...,2]))
    cnt=h.ravel()[ix].cumsum()[end]
    simp=cnt/max(1,np.isin(n,[1,2]).sum())
    utility=-np.maximum(0,ACTION_TARGET-acc)-np.maximum(0,SIMPLE_TARGET-simp)
    q=int(np.argmax(utility))
    yield dict(mode='specialist',bias=allowed,threshold=float(co[end[q]]))
    for floor in (ACTION_TARGET,.92,1.):
        can=np.flatnonzero(acc>=floor)
        if not len(can):can=np.flatnonzero(acc==acc.max())
        k=can[np.lexsort((acc[can],cnt[can]))[-1]]
        yield dict(mode='specialist',bias=allowed,threshold=float(co[end[k]]))

def select():
    d,days=cache('validation');y=targets(d);cal=validation_dates(days);group=bins(d)
    original=d['native'][...,0].cpu().numpy()
    off=offsets(original,y[...,0],group,cal)
    m=restore_head('trajectory')
    out,ck=outputs(m,d,True);cp=heads(d,m)
    best=None;rows_=[]
    for adjust in (False,True):
        base=original+off[group] if adjust else original
        for bias in (0.,1.,2.,3.5,6.):
            for beta in (0.,1.,3.,8.,16.):
                o=out.copy();o[...,0]=score(base,cp,out,bias,beta)
                for p in summaries(o[cal],y[cal],bias):
                    v=details(o[~cal],y[~cal],p);c=details(o[cal],y[cal],p)
                    acc=min(v['accuracy'],c['accuracy'])
                    quality=grade(dict(accuracy=acc,simple_exact=min(v['simple_exact'],c['simple_exact'])))
                    item=dict(beta=beta,policy=p,offsets=off.tolist() if adjust else [0.]*36,
                              calibration=c,confirmation=v,sha256=read(ROOT/'trajectory/selection.json')['sha256'])
                    if best is None or quality>best[0]:best=(quality,item)
                    rows_.append([adjust,bias,beta,p['threshold'],v['accuracy'],c['accuracy'],v['simple_exact'],c['simple_exact']])
    fit.write(ROOT/'opportunity_validation.json',rows_)
    fit.write(ROOT/'opportunity_lock.json',best[1])

def test():
    v=read(ROOT/'opportunity_lock.json')
    assert read(ROOT/'trajectory/selection.json')['sha256']==v['sha256']
    d,days=cache('test');y=targets(d)
    m=restore_head('trajectory')
    o,ck=outputs(m,d,True);cp=heads(d,m);base=d['native'][...,0].cpu().numpy()+np.array(v['offsets'])[bins(d)]
    p=v['policy'];o[...,0]=score(base,cp,o,p['bias'],v['beta'])
    met=details(o,y,p,days)
    fit.write(ROOT/'opportunity_test.json',dict(metrics=met,ci95=bootstrap(met['by_day']),field_oracles=oracle_stats(ck,y)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['select','test'])
    if parser.parse_args().mode=='select':select()
    else:test()
