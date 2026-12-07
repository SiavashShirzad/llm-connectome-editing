import pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
act=n[(n.iloc[:,:4]>0).any(axis=1)];print(len(act))
s=e[e.post.isin(av)&e.pre.isin(act.index)&(e.w>0)]
s=s.assign(**{k:n[k].reindex(s.pre).values for k in n.columns})
print(s.sort_values('w',ascending=False).head(25).to_string())
# A-specific active neurons
sp=n[(n.baseline_A_hz>0)&(n.baseline_B_hz==0)&(n.baseline_C_hz==0)&(n.baseline_D_hz==0)];print(len(sp))
print(sp.sort_values('baseline_A_hz',ascending=False).head(15))
# 2-hop: excit edges from act into neurons that target av with w>0
for t in (3911,125397):
    q=e[(e.post==t)&e.pre.isin(act.index)];q=q.assign(a=n.baseline_A_hz.reindex(q.pre).values);print(t,q.sort_values('w').iloc[[0,1,2,-3,-2,-1]].to_string())
