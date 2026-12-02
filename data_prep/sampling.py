"""Account sampling for RL training, independent of the future market/returns."""
import csv
import numpy as np
from dataset import ROOT,load_stage,quota
ps,a=load_stage('rl','train')
allowed=np.array([quota(p['annual_leg_budget'],p['sessions'],p['frequency_phase']) for p in ps])
stratum=np.where(allowed==0,'inactive',np.where(allowed==1,'one','multiple'))
weights={'inactive':.40,'one':.30,'multiple':.30}
with (ROOT/'output/rl/train/sampling.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['id','budget_stratum','sample_probability','natural_importance_weight'])
    for p,key in zip(ps,stratum):
        pr=weights[key]/(stratum==key).sum()
        w.writerow([p['id'],key,pr,1/(len(ps)*pr)])
