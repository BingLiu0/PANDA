"""Load the selected 50-epoch experiment and generate the original packed Portfolio codes."""
import numpy as np
import torch
from common import ROOT,FRONT,read,load_policy,fit,capture
from select_eval import restore_head,restore_gate,bins
from memory import add_lags
from event import signals,EventGate
from value_gate import ValueGate
from opportunity import confidence

class SelectedPortfolio:
    def __init__(self,control='primary',final=False):
        lock=read(ROOT/'acceptance_lock.json')
        self.plan=lock[control]; self.final=final
        h=self.plan['head'];g=self.plan['gate']
        self.front,_=load_policy(FRONT/'joint')
        self.head=None if h=='fixed_decoder' else restore_head(h)
        self.networks={}
        if self.head is not None and final:self.load_epoch(self.head,h)
        for arm in ((['pace','wide'] if g=='average' else [g])):
            if arm in ('event','value','pace','wide'):
                # Instantiate on the size of the first real input.
                self.networks[arm]=None
        for arm,sha in lock['hashes'].items():
            sel=read(ROOT/arm/'selection.json')
            assert fit.digest(ROOT/arm/sel['checkpoint'])==sha

    def load_epoch(self,m,arm):
        file='epoch_50.pt' if self.final else read(ROOT/arm/'selection.json')['checkpoint']
        m.load_state_dict(torch.load(ROOT/arm/file,map_location='cpu',weights_only=True)['model'])
        return m.eval()

    def gate(self,name,d,original):
        if name=='head':return original
        if name=='joint':return d['native'][...,0]
        if name=='average':
            return (self.gate('pace',d,original)+self.gate('wide',d,original)+self.gate('joint',d,original))/3.
        if name in ('pace','wide'):
            if self.networks[name] is None:self.networks[name]=self.load_epoch(restore_gate(name,d),name)
            return self.networks[name](d)[...,0]
        x=signals(d)
        if self.networks[name] is None:
            cls=ValueGate if name=='value' else EventGate
            self.networks[name]=self.load_epoch(cls(x.shape[-1]).cuda(),name)
        raw=self.networks[name](x,d['native'][...,0])
        return raw[...,0] if name=='value' else raw

    @torch.inference_mode()
    def sequence(self,market,current_weights,executed_actions,executed_codes,executed_weights):
        batch=(market,current_weights,executed_actions,executed_codes,executed_weights)
        d=capture(self.front,batch)
        for k in ('asset','glob'):d[k]=d[k].half()
        if self.plan['head']=='traces':add_lags(d)
        shape=current_weights.shape[:2];policy=self.plan['policy']
        r={k:v.flatten(0,1) for k,v in d.items()}
        if self.head is None:
            from reused_decoder import alternatives
            e,c,x,b=self.front.inputs(batch);z=self.front.logits(x,b)
            o=alternatives(self.front,e,c,z).flatten(0,1);raw,sz=o[:,0],o[:,1:4].clone()
            s,f,sec,byte=o[:,4:].long().unbind(-1)
        else:
            raw,sz,s,f,sec,byte=self.head.generate(r)
        g=self.gate(self.plan['gate'],d,raw.reshape(shape))
        index=torch.as_tensor(bins(d),device=market.device)
        off=torch.tensor(self.plan['offsets'],device=market.device,dtype=torch.float64)[index]
        score=g.double()+off
        sz[:,0]+=policy['bias']
        size=1+sz[:,:2 if policy['mode']=='specialist' else 3].argmax(-1)
        if 'beta' in self.plan:
            _,_,p1,p2=confidence(self.head,r)
            cp=torch.where(size==1,p1,p2).reshape(shape)
            score=score.clamp(-25,25).sigmoid()*(2+self.plan['beta']*cp)-1
        score=score.float();trade=score>=policy['threshold']
        two=size==2;which=torch.where(two,f+1+12*(sec+1),s+1)
        key=torch.stack([which,torch.where(two,byte,0),torch.zeros_like(which)],-1)
        complex_=size==3
        if complex_.any():
            e,c,x,b=self.front.inputs(batch)
            z=self.front.logits(x,b)[...,1:].flatten(0,1)[complex_].clone();z[:,:2]=-1.e4
            key[complex_]=self.front.native._generate(e.flatten(0,1)[complex_],c.flatten(0,1)[complex_],count_logits_override=z)
        return score,trade,torch.where(trade[...,None],key.reshape(*shape,3),0)

    @torch.inference_mode()
    def next(self,market,current_weights,executed_actions,executed_codes,executed_weights):
        b,t=current_weights.shape[:2]
        if not 1<=t<=78 or any(x.shape[:2]!=(b,t-1) for x in (executed_actions,executed_codes,executed_weights)):
            raise ValueError('Expected one account-day prefix with t observations and t-1 executed decisions')
        def extend(x):
            return torch.cat([x,x.new_zeros((b,1,*x.shape[2:]))],1)
        score,act,key=self.sequence(market,current_weights,extend(executed_actions),extend(executed_codes),extend(executed_weights))
        return score[:,-1],act[:,-1],key[:,-1]
