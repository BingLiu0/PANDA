"""Train only on natural expert trajectories; archive each complete checkpoint."""
import argparse
import json
import time
import numpy as np
import torch
from shape_policy import ROOT as BASE,HistoryShape,fit
ROOT=BASE
from evaluate import validate,test_eval

def model(arm="history"):
    torch.manual_seed(fit.SEED);torch.cuda.manual_seed_all(fit.SEED);torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    m=HistoryShape()
    status=m.load_state_dict(fit.build_model().state_dict(),strict=False)
    assert set(status.missing_keys)=={k for k,p in m.named_parameters() if p.requires_grad} and not status.unexpected_keys
    if arm in ("guard","kernel","conditional"):
        m.log_temperature.requires_grad_(False)
        m.mix_ceiling=.50
    if arm=="kernel":
        from kernel import kernelize
        kernelize(m)
    if arm=="conditional":
        from conditional import install
        install(m)
    return m.cuda()

def losses(m,d):
    v=fit.hard_eval(m,d)
    v['joint']=v['gate']+v['trades']/v['points']*(v['count']+v['order']+v['shape'])
    return v

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--arm',choices=("history","guard","kernel","conditional"),default="history")
    a=parser.parse_args()
    global ROOT
    ROOT=BASE if a.arm=="history" else BASE/a.arm
    ROOT.mkdir(exist_ok=True)
    m=model(a.arm);t=fit.Tape()
    if a.test:
        lock=json.loads((ROOT/'lock.json').read_text())
        test=fit.open_native('test',t); scores=[]
        for ep in range(13):
            f=ROOT/f'epoch_{ep:02}.pt'
            assert fit.digest(f)==lock['hashes'][str(ep)]
            ck=torch.load(f,map_location='cpu',weights_only=True)
            m.load_state_dict(ck['model'])
            loss=losses(m,test)
            scores.append(dict(epoch=ep,test_joint=loss['joint']))
            if ep in lock['epochs']:
                fit.write(ROOT/f'test_{ep:02}.json',dict(epoch=ep,loss=loss,natural=test_eval(m,test,ck['threshold'])))
        fit.write(ROOT/'retrospective_test_loss.json',scores)
        return
    tr=fit.open_native('train',t);val=fit.open_native('validation',t)
    pars=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(pars,lr=.002,betas=(.9,.98),weight_decay=.01)
    fit.write(ROOT/"config.json",dict(arm=a.arm,epochs=12,steps_per_epoch=313,seed=fit.SEED,source_sha256=fit.START_SHA,peak_lr=.002,warmup=12,minimum_lr=.0001,adamw_betas=[.9,.98],weight_decay=.01,clip=1.,objective="natural per-decision joint NLL",trainable=sum(p.numel() for p in pars),mix_ceiling=getattr(m,"mix_ceiling",.95),temperature_trainable=m.log_temperature.requires_grad))
    hist=[]
    for ep in range(13):
        if ep:
            m.train();start=time.monotonic()
            ix=torch.as_tensor(np.random.default_rng(fit.SEED+ep).permutation(len(tr)),device='cuda').split(32)
            for j,i in enumerate(ix,1):
                step=(ep-1)*313+j;t0=time.monotonic()
                rate=.002*(step/12 if step<=12 else .05+.95*(1+np.cos(np.pi*(step-12)/(3756-12)))/2)
                for g in opt.param_groups:g['lr']=rate
                opt.zero_grad(set_to_none=True)
                value=fit.objective('joint_token',*fit.terms_for(m,tr,i),len(i)*78)
                value.backward()
                gn=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True);opt.step()
                if j==1 or j%20==0 or j==313:
                    fit.write(ROOT/'progress.json',dict(stage='train',epoch=ep,step=j,steps=313,updates=step,total=3756,seconds_per_step=time.monotonic()-t0,batch_loss=float(value),lr=rate,grad_norm=float(gn)))
        train,valid=losses(m,tr),losses(m,val);v=validate(m,val)
        row=dict(epoch=ep,updates=ep*313,train_joint=train['joint'],val_joint=valid['joint'],training_seconds=(time.monotonic()-start if ep else None),losses=dict(train=train,validation=valid),threshold=v['threshold'],confirm_hits=v['confirmation']['hits'],confirm_trades=v['confirmation']['expert'],confirmation=v['confirmation'])
        hist.append(row);fit.write(ROOT/'epochs.json',hist)
        fit.save(ROOT/f'epoch_{ep:02}.pt',dict(epoch=ep,threshold=v['threshold'],model=m.state_dict()))
        print(ep,row['train_joint'],row['val_joint'],row['confirm_hits'],[s['hits'] for s in row['confirmation']['sizes']],flush=True)
    strict=max(hist,key=lambda h:(h['confirm_hits'],-h['val_joint']))['epoch']
    joint=min(hist,key=lambda h:h['val_joint'])['epoch']
    fit.write(ROOT/'lock.json',dict(epochs=sorted({strict,joint,12,0}),strict=strict,joint=joint,hashes={e:fit.digest(ROOT/f'epoch_{e:02}.pt') for e in range(13)}))
    fit.write(ROOT/'progress.json',dict(stage='completed',epoch=12,updates=3756,total=3756))

if __name__=='__main__':main()
