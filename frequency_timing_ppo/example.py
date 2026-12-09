"""Two sequential 5-minute decisions for one synthetic account."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from bars import MarketEncoder
from panda_inference import PortfolioPolicy

def main():
    enc=MarketEncoder()
    policy=PortfolioPolicy(batch_size=1)
    rng=np.random.default_rng(203)
    # Last 32 completed bars of the preceding full regular trading session.
    start=datetime(2026,1,5,13,20,tzinfo=ZoneInfo('America/New_York'))
    timestamps=np.array([int((start+timedelta(minutes=5*i)).timestamp()) for i in range(32)])
    price=100*np.exp(np.cumsum(rng.normal(0,.002,(1,10,32)),axis=-1))
    opening=np.concatenate([price[:,:,:1],price[:,:,:-1]],axis=-1)
    vol=rng.integers(5000,15000,size=price.shape)
    bars=np.stack([opening,np.maximum(opening,price)*1.001,np.minimum(opening,price)*.999,
                   price,vol,price*vol],axis=-1)
    day='2026-01-06'
    w=np.full((1,11),.05);w[:,-1]=.50
    used=0
    for clock,visible in [('09:30',price[:,:,-1]),('09:35',price[:,:,-1]*1.0001)]:
        market=enc.encode(bars,timestamps,visible)
        result=policy.predict(market,w,day,annual_budget=48,used_budget=used,
                              max_drawdown_limit=.15,current_drawdown=0.,historical_max_drawdown=0.)
        go=result['trade'];target=result['target_weights']
        print(day,clock,'TRADE' if go[0] else 'HOLD','code',result['code'][0].tolist(),
              'target',target[0].round(6).tolist())
        # Demonstration only: accept the target at a fixed price. Your simulator supplies actual fills/weights.
        filled=go & (np.abs(target-w).max(axis=1)>1e-8)
        w=np.where(filled[:,None], target, w)
        policy.observe_fill(filled,w)
        used+=int(filled[0])

if __name__=='__main__':
    main()
