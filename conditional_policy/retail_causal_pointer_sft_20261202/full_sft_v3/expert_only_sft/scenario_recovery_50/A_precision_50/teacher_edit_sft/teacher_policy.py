"""Selected portfolio predictor on native SFT teacher-prefix batches."""
import json
import numpy as np
import torch
from sft_cache import HERE,AllocationPolicy,features
from structure_sft import Structure
from action_sft import OLD_T
from native_shape_sft import Shape
from history_copy_sft import CopyShape,maskkey,unpack
from joint_edit_sft import JointEdit
from evaluate_sft import restore

class TeacherPolicy:
    def __init__(self):
        self.old=AllocationPolicy()
        self.shape=restore(Shape(),'shape')
        self.joint=restore(JointEdit(),'joint')
        self.copy=restore(CopyShape(),'copy')
        self.rule=json.loads((HERE/'joint_selection.json').read_text())
        self.first=json.loads((HERE/'selection.json').read_text())['structure']['config']
        arm=self.first[0]
        self.structure=restore(Structure(arm),arm) if arm!='old' else None
    @torch.inference_mode()
    def predict(self,batch,return_fields=False):
        b,t=batch[1].shape[:2];self.old.set_grid(np.arange(b),np.arange(t))
        state=self.old.state(batch);score,v,e,c,slot,have=state
        x,g,h,_=features(self.old,batch,state)
        # Use the same storage precision as the separately validated SFT input contract.
        x=x.half();g=g.half()
        size=self.old.get_size(v,c,have,self.old.settings['blend'])
        trained=torch.as_tensor(self.old.lock['trained'],device=c.device)[size-1]&have
        base=self.old.make_codes(e,c,v,size,trained)
        active=torch.as_tensor(self.old.settings['allocation'],device=c.device)[size-1]
        if active.any():base[active]=self.old.alloc.generate(e[active],c[active],base[active])
        prob,s,conf=self.joint.predict(x,g)
        route=self.rule['rule']['name']
        def use(model,code):
            return torch.where((maskkey(model)==maskkey(base))[:,None],base,code)
        def generated(support):return self.shape.distribution(x,g,support,h)
        def first_round():
            arm,minimum,shape=self.first
            if arm!='old':
                m=self.structure
                support=m.predict(x,g);_,cn,ed=m(x,g)
                confident=(cn if arm=='direct' else ed.flatten(1)).softmax(1).amax(1)>=minimum
                candidate=generated(support)
            else:candidate=base;confident=torch.zeros_like(size,dtype=torch.bool)
            order,_=unpack(base);support=(order[:,:,None]==torch.arange(1,12,device=c.device)[None,None]).any(1)
            if shape=='legacy_if_same':return torch.where(confident[:,None],use(candidate,candidate),base)
            code=torch.where(confident[:,None],candidate,generated(support))
            if shape=='legacy_small':
                return torch.where(((maskkey(code)==maskkey(base))&(size<=2))[:,None],base,code)
            return code
        if route=='old':codes=base
        elif route.startswith('first_round'):codes=first_round()
        else:
            new=generated(s);codes=use(new,new)
            if 'conf_' in route:
                cutoff=float(route.split('conf_')[1].split('_')[0])
                codes=torch.where((conf>=cutoff)[:,None],codes,first_round())
        if route.endswith('preserve_single'):codes=torch.where((size==1)[:,None],base,codes)
        candidate,p,n=self.copy.candidates(x,g,h,codes)
        low,high=self.rule['rule']['copy']
        change=((n==2)&(p>=low))|((n>=3)&(p>=high))
        codes=torch.where(change[:,None],candidate,codes)
        mix=self.rule['gate']['mix'];threshold=self.rule['gate']['threshold']
        logit=(1-mix)*(score-OLD_T)*2+mix*torch.logit(prob.clamp(1e-6,1-1e-6))
        go=logit>=threshold
        if return_fields:
            count=self.old.front.native.fields(codes)[1]
            trained=torch.as_tensor(self.old.lock['trained'],device=c.device)[count-1]&have
            forced=self.old.make_codes(e,c,v,count,trained)
            active=torch.as_tensor(self.old.settings['allocation'],device=c.device)[count-1]
            if active.any():forced[active]=self.old.alloc.generate(e[active],c[active],forced[active])
            return codes,forced,logit,base
        return go.reshape(b,t),torch.where(go[:,None],codes,0).reshape(b,t,3)

def verify(final=False):
    from sft_cache import fit,write
    if final:
        from conditional_sft import ConditionalPolicy
        p=ConditionalPolicy()
    else:p=TeacherPolicy()
    d=fit.open_native('test',fit.Tape())
    with np.load(HERE/('conditional_test_final.npz' if final else 'joint_test_final.npz')) as f:
        ref=f['pred'].reshape(-1,78,3)
    ids=np.random.default_rng(98).choice(len(d),20,replace=False)
    b=d.batch(torch.as_tensor(ids,device='cuda'))
    go,codes=p.predict(b)
    np.testing.assert_array_equal(codes.cpu().numpy(),ref[ids])
    checks={}
    for t in (0,1,19,63,77):
        short=tuple(v[:,:t+1].contiguous().clone() for v in b)
        for v in short[2:]:v[:,-1]=0
        pred=p.predict(short)[1][:,-1].cpu().numpy()
        checks[str(t)]=int((pred==ref[ids,t]).all(1).sum())
        np.testing.assert_array_equal(pred,ref[ids,t])
    write('final_inference_check.json' if final else 'inference_check.json',dict(accounts=len(ids),all_steps=len(ids)*78,blank_current_label_checks=checks))

if __name__=='__main__':
    import sys
    verify('final' in sys.argv[1:])

