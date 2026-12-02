"""Interactive portfolio rollout using frozen market paths. Initial state only is fixed."""
import numpy as np
from dataset import market_window,post_fee,quota,reward

class PortfolioEnv:
    def __init__(self,panel,accounts,arrays,i,codec):
        g=int(arrays['group'][i])
        self.day=int(arrays['day'][g]);self.pool=arrays['pool'][g]
        self.panel=panel;self.profile=accounts[i];self.codec=codec
        self.horizon=int(arrays['horizon'][g]);self.p=self.profile
        self.last=panel['bars'][self.day-1,-1,self.pool,3].astype(float)
        self.w=arrays['initial'][i].copy();self.hold=self.w.copy()
        self.nav=self.hnav=self.peak=1.;self.mdd=0.;self.legs=self.step_n=0
        self.history=[];self.actions=[];self.done=False
        self.preclose_peak=1.;self.preclose_mdd=0.
    def observe(self):
        if self.done:raise ValueError('episode finished')
        d,j=divmod(self.step_n,78);day=self.day+d
        mark=self.last if j==0 else self.panel['delayed'][day,j-1,self.pool]
        value=self.w*np.r_[mark/self.last,1.];gross=value.sum()
        budget=self.p['max_drawdown'];annual=self.p['annual_leg_budget']
        allowance=int(quota(annual,self.step_n/78,self.p['frequency_phase']))
        seen_nav=self.nav*gross
        seen_peak=max(self.peak if j==0 else self.preclose_peak,seen_nav)
        seen_mdd=max(self.mdd if j==0 else self.preclose_mdd,1-seen_nav/seen_peak)
        return dict(observed_peak=seen_peak*self.p['initial_nav'],observed_mdd=seen_mdd,
                    current_drawdown=1-seen_nav/seen_peak,timestamp=int(self.panel['opening'][day]+j*300),
                    market_5m=market_window(self.panel,day,j,self.pool),
                    symbols=self.p['pool'],current_weights=value/gross,
                    nav=self.nav*gross*self.p['initial_nav'],history=self.history[-64:],
                    history_actions=self.actions[-64:],max_drawdown=budget,annual_leg_budget=annual,
                    filled_legs=self.legs,accrued_leg_budget=allowance,frequency_phase=self.p['frequency_phase'],
                    strategy=self.p['strategy'],elapsed=self.step_n)
    def step(self,token=None):
        obs=self.observe();d,j=divmod(self.step_n,78);day=self.day+d
        fill=self.panel['fill'][day,j,self.pool].astype(float)
        end=self.panel['bars'][day,j,self.pool,3].astype(float)
        amount=self.w*np.r_[fill/self.last,1.]
        self.nav*=amount.sum();actual=amount/amount.sum()
        self.peak=max(self.peak,self.nav);self.mdd=max(self.mdd,1-self.nav/self.peak)
        if token is not None:
            target=self.codec.decode(token,len(self.pool))
            retain=float(post_fee(actual,target))
            legs=int((abs(retain*target[:-1]-actual[:-1])>1e-8).sum())
            self.legs+=legs;self.nav*=retain;actual=target
            self.history.append(list(token));self.actions.append(1)
        else:
            self.history.append(self.codec.encode(obs['current_weights']));self.actions.append(0)
        self.preclose_peak=self.peak;self.preclose_mdd=self.mdd
        amount=actual*np.r_[end/fill,1.]
        self.w=amount/amount.sum();self.nav*=amount.sum()
        held=self.hold*np.r_[end/self.last,1.];self.hold=held/held.sum();self.hnav*=held.sum()
        self.peak=max(self.peak,self.nav);self.mdd=max(self.mdd,1-self.nav/self.peak)
        self.last=end;self.step_n+=1;self.done=self.step_n==78*self.horizon
        allowed=int(quota(self.p['annual_leg_budget'],self.step_n/78,self.p['frequency_phase']))
        utility=float(reward(self.nav-1,self.hnav-1,self.mdd,self.p['max_drawdown'],self.legs,allowed))
        return (None if self.done else self.observe()),(utility if self.done else 0.),self.done,dict(
            net_return=self.nav-1,hold_return=self.hnav-1,mdd=self.mdd,legs=self.legs,allowed=allowed,
            drawdown_excess=max(0,self.mdd-self.p['max_drawdown']),leg_excess=max(0,self.legs-allowed))
