"""Condition each native RVQ byte on earlier executed allocations in this trajectory."""
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
import fit
from model import ASSETS,CONTEXT
from model_v3 import SeparatePortfolioHeads

K=6
PAYLOAD=11+8+1
FEATURES=9

class HistoryShape(SeparatePortfolioHeads):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.expert_score=nn.Sequential(nn.Linear(FEATURES,24),nn.SiLU(),nn.Linear(24,1))
        self.mix_gate=nn.Parameter(torch.zeros(12,self.max_stages))
        self.log_temperature=nn.Parameter(torch.zeros(12,self.max_stages))

    def token(self,action,key,weights):
        original=super().token(action,key,weights)
        order,_,digits=self.fields(key)
        suffix=torch.cat([order.float(),F.pad(digits,(0,8-digits.shape[-1])).float(),action[...,None].float()],-1)
        return torch.cat([original,suffix],-1)

    def context(self,market,w,previous,mem,age,slot):
        suffix=mem[...,-PAYLOAD:]
        e,c=super().context(market,w,previous,mem[...,:-PAYLOAD],age,slot)
        valid=(age>=0)&(age<CONTEXT)
        usable=valid[None]&(suffix[:,None,:, -1]==1)
        distance=torch.where(usable, age[None]+1, CONTEXT+1)
        d,ix=distance.topk(min(K,distance.shape[-1]),dim=-1,largest=False,sorted=True)
        rows=torch.arange(len(ix),device=c.device)[:,None,None]
        past=suffix[rows,ix][...,:-1]
        payload=torch.cat([past,d[...,None].float()],-1)
        payload=F.pad(payload,(0,0,0,K-ix.shape[-1]),value=CONTEXT+1)
        return e,torch.cat([c,w,payload.flatten(-2)],-1)

    def trigger(self,e,c):
        return super().trigger(e,c[...,:self.width+7])

    def shape_sources(self,context,n,order,positive):
        raw=context[...,self.width+7:]
        current=raw[:,:11]
        past=raw[:,11:].reshape(-1,K,PAYLOAD)
        past_order=past[:,:,:11].long()
        past_digits=past[:,:,11:19].long()
        distance=past[:,:,-1]
        valid=(distance<=CONTEXT)&((past_order>0).sum(-1)==n[:,None])
        order_eq=(past_order==order[:,None]) | (~positive[:,None])
        near=(past_order==order[:,None]).float()*positive[:,None]
        same_set=(past_order[:,:,:,None]==order[:,None,None,:])&positive[:,None,None,:]
        overlap=same_set.any(-1).sum(-1)/n[:,None]
        weighted=current.gather(1,(order-1).clamp_min(0))*positive
        cash=(((order==ASSETS)&positive).any(-1)).float()
        source=torch.stack([distance/CONTEXT,1/distance.clamp_min(1).sqrt(),order_eq.all(-1).float(),overlap,
            near.sum(-1)/n[:,None],(n[:,None]/11).expand_as(distance),
            cash[:,None].expand_as(distance),weighted.sum(-1,keepdim=True).expand_as(distance),
            current.amax(-1,keepdim=True).expand_as(distance)],-1)
        return past_digits,valid,self.expert_score(source).squeeze(-1)-distance.log1p()*.5,source

    def adjust_shape(self,base,j,n,hist_bytes,survives,scores,source):
        temp=self.log_temperature[n,j].clamp(-.7,.7).exp()
        baseline=F.log_softmax(base/temp[:,None],-1)
        weights=scores.masked_fill(~survives,-1.e4).softmax(-1)*survives
        copy=torch.zeros_like(base).scatter_add(1,hist_bytes[...,j].clamp(0,255),weights)
        mix=self.mix_gate[n,j].clamp(0,getattr(self,"mix_ceiling",.95))*survives.any(-1)
        if hasattr(self,"evidence_gate"):
            from conditional import mixture
            mix=mixture(self,j,n,source,survives,mix)
        probabilities=(1-mix[:,None])*baseline.exp()+mix[:,None]*copy
        return probabilities.clamp_min(1.e-30).log()

    def _generate(self, e, context, labels=None, weights=None, force_order=False,
                  temperatures=(1.,1.,1.), capture=None, count_logits_override=None):
        teacher = labels is not None and not force_order
        raw = context[...,:self.width]
        c = raw + self.code_context_adapter(raw)
        e = e + self.code_asset_adapter(e)
        count_logits = self.count(c) if count_logits_override is None else count_logits_override
        if labels is None:
            n = count_logits.argmax(-1)+1
        else:
            gold_order, n, gold_bytes = self.fields(labels)
        member_logits, allocation_logits = self.auxiliary_logits(e,c)
        initial = c + self.size(n)
        h = self.pointer_start(initial).tanh()
        pointer_keys = self.pointer_keys(e)
        used = torch.zeros_like(member_logits, dtype=torch.bool)
        rows = torch.arange(len(n),device=n.device)
        order = torch.zeros(len(n),ASSETS,dtype=torch.long,device=n.device)
        order_loss = c.new_zeros(len(n),dtype=torch.float32)
        summary = torch.zeros_like(h)
        if capture is not None:
            capture["count"].append((count_logits.float(), n-1, rows))
        for j in range(int(n.max())):
            active = n>j
            q = self.pointer_query(h+self.steps.weight[j])
            logits = ((pointer_keys*q[:,None]).sum(-1)/math.sqrt(self.width) + member_logits).float()
            logits = logits.masked_fill(used,-1.e4)
            chosen = logits.argmax(-1) if labels is None else (gold_order[:,j]-1).clamp_min(0)
            if teacher:
                order_loss = order_loss + F.cross_entropy(logits/temperatures[1],chosen,reduction="none")*active
                if capture is not None:
                    capture["order"].append((logits[active],chosen[active],rows[active]))
            order[:,j] = (chosen+1)*active
            used = used | (F.one_hot(chosen,ASSETS).bool() & active[:,None])
            item = e[rows,chosen]+self.steps.weight[j]
            h = torch.where(active[:,None],self.pointer_cell(item,h),h)
            summary = summary + self.order_read(item)*active[:,None]

        shape_h = self.order_hidden(torch.cat([h,initial+summary/n[:,None].sqrt()],dim=-1))
        ranked = e.gather(1,(order-1).clamp_min(0)[...,None].expand(-1,-1,self.width))
        positive = order>0
        selected_mean = (ranked*positive[...,None]).sum(1)/n[:,None]
        # At the final selected position there is no weaker neighbour. Its contrast is zero.
        successor = torch.roll(ranked,-1,dims=1)
        has_next = torch.arange(ASSETS,device=n.device)[None] < n[:,None]-1
        contrast = (ranked-successor)*has_next[...,None]
        gap_features = torch.cat([ranked-selected_mean[:,None],contrast,shape_h[:,None].expand_as(ranked)],dim=-1)
        base_gap = self.gap(ranked+self.steps.weight+shape_h[:,None]).squeeze(-1)
        gaps = F.softplus(base_gap + self.gap_adapter(gap_features).squeeze(-1)).float()*positive
        mass = gaps.flip([-1]).cumsum(-1).flip([-1])
        mass = mass/mass.sum(-1,keepdim=True).clamp_min(1.e-8)
        residual = torch.where(self.square_root[n,None],mass.clamp_min(1.e-12).sqrt()*positive,mass)
        shape_loss = c.new_zeros(len(n),dtype=torch.float32)
        stages = self.stages[n]
        digits = torch.zeros(len(n),8,dtype=torch.long,device=n.device)
        hist_bytes,survives,scores,source=self.shape_sources(context,n,order,positive)
        use_kernel=hasattr(self,"kernel_mixture")
        if use_kernel:
            from kernel import blend,anchor_weights
            anchors,anchor_mask,hscores=anchor_weights(self,context,n,order,positive,hist_bytes,survives,scores)
            offset=torch.zeros_like(mass)
        previous_byte = torch.zeros_like(shape_h)
        for j in range(int(stages.max())):
            active = stages>j
            bank = self.books[n,j]
            scale = self.scale[n,j].sqrt()[:,None]
            normalized = (residual/scale).clamp(-12,12)
            shape_h = self.shape_cell(previous_byte+self.shape_step.weight[j]+self.residual_embed(normalized),shape_h)
            direction = residual + scale*.5*self.rvq_adapter(shape_h).tanh()*positive
            affinity = (2*(bank*direction[:,None]).sum(-1)-bank.square().sum(-1))/self.scale[n,j,None]
            affinity = (affinity-affinity.amax(-1,keepdim=True)).clamp_min(-12.)
            logits = self.byte_output[j](shape_h).float()+self.byte_prior[n,j]+F.softplus(self.geometry[n,j,None])*affinity
            logits=self.adjust_shape(logits,j,n,hist_bytes,survives,scores,source)
            if use_kernel:
                logits=blend(self,n,j,logits,anchors,anchor_mask,hscores,offset)
            digit = gold_bytes[:,j] if teacher else logits.argmax(-1)
            if use_kernel:
                offset=offset+bank[rows,digit]
            survives=survives & (hist_bytes[:,:,j]==digit[:,None])
            if teacher:
                shape_loss = shape_loss + F.cross_entropy(logits/temperatures[2],digit,reduction="none")*active
                if capture is not None:
                    capture["shape"].append((logits[active],digit[active],rows[active]))
            digits[:,j] = digit*active
            previous_byte = self.byte_embed(256*j+digit)
            residual = residual - bank[rows,digit]

        if not teacher:
            return torch.stack([(order*self.pow12).sum(-1),(digits[:,:4]*self.pow256).sum(-1),
                                (digits[:,4:]*self.pow256).sum(-1)],dim=-1)
        terms = dict(count=F.cross_entropy(count_logits.float()/temperatures[0],n-1,reduction="none"),
                     order=order_loss,shape=shape_loss,size=n,stages=stages)
        if weights is not None:
            terms["membership"] = F.binary_cross_entropy_with_logits(member_logits.float(),(weights>0).float(),reduction="none").mean(-1)
            terms["weight"] = .5*(allocation_logits.float().softmax(-1)-weights).abs().sum(-1)
            ranked_gold = weights.gather(1,(order-1).clamp_min(0))*positive
            terms["ordered_weight"] = .5*(mass-ranked_gold).abs().sum(-1)
        return terms

