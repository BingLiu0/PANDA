"""Streaming inference. Keep one instance per stable batch of accounts."""
from types import SimpleNamespace
from _policy import ROOT, ProposalModel, Gate, Stream, proposal, tensor
import numpy as np
import torch

def weights(x, n):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (n, 11) or not np.isfinite(x).all() or (x<0).any() or not np.allclose(x.sum(1),1,atol=3e-6,rtol=0):
        raise ValueError("Expected a long-only [batch,11] portfolio summing to one")
    return x

class PortfolioPolicy:
    @torch.inference_mode()
    def __init__(self, batch_size=1):
        self.n = batch_size
        self.t = 0
        self.pending = None
        self.parent = ProposalModel()
        self.gate = Gate('learned').cuda().eval()
        state = torch.load(ROOT/'timing.pt', map_location='cpu', weights_only=True)
        self.gate.load_state_dict(state['head'], strict=True)
        self.stream = Stream(self.parent.base, batch_size)
        self.last_target = np.full((batch_size,11), np.nan)

    @torch.inference_mode()
    def predict(self, market, current_weights, trading_date, annual_budget, used_budget,
                max_drawdown_limit, current_drawdown, historical_max_drawdown):
        if self.pending is not None:
            raise RuntimeError('Call observe_fill once after each decision')
        n = self.n
        def vector(x, dtype):
            return np.broadcast_to(np.asarray(x,dtype=dtype), (n,)).copy()
        w = weights(current_weights,n)
        market = np.ascontiguousarray(market, dtype=np.float32)
        if market.shape != (n,10,59) or not np.isfinite(market).all():
            raise ValueError('Expected finite [batch,10,59] market observations')
        dates=vector(trading_date,'datetime64[D]')
        if np.isnat(dates).any():raise ValueError('Missing trading date')
        budget,used,limit,cur,hist=[vector(x,float) for x in
            (annual_budget,used_budget,max_drawdown_limit,current_drawdown,historical_max_drawdown)]
        if not np.isfinite([budget,used,limit,cur,hist]).all() or (np.stack([budget,used,limit,cur,hist])<0).any() or (np.stack([cur,hist,limit])>1).any() or (cur>hist+1e-7).any() or ((budget%1!=0)|(used%1!=0)).any():
            raise ValueError('Invalid budget or drawdown values')
        risk = 4*np.column_stack((limit,hist,cur,limit-hist))
        ledger = SimpleNamespace(annual=budget, trades=used, m={'dates':dates},
            day=np.arange(n)-self.t//78, last_filled_target=self.last_target,
            observe=lambda t:(w,risk,None))
        x,valid,code,target=proposal(self.parent,self.stream,tensor(market),market,w,risk,self.t,ledger)
        trade = valid & (self.gate(tensor(x)).cpu().numpy()>=0)
        code=np.where(trade[:,None],code,0)
        self.pending = trade.copy(),code.copy(),target.copy()
        return {'trade':trade,'code':code,'target_weights':np.where(trade[:,None],target,w)}

    @torch.inference_mode()
    def observe_fill(self, filled, post_weights):
        if self.pending is None:raise RuntimeError('Call predict first')
        filled=np.asarray(filled, dtype=bool)
        trade,code,target=self.pending
        if filled.shape!=(self.n,) or (filled & ~trade).any():raise ValueError('Unexpected fill')
        post=weights(post_weights,self.n)
        self.stream.append(tensor(filled),tensor(np.where(filled[:,None],code,0)),tensor(post.astype('f4')))
        self.last_target[filled]=target[filled]
        self.pending=None
        self.t+=1
