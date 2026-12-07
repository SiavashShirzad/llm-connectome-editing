import pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
sp=n[(n.baseline_A_hz>0)&(n.baseline_B_hz==0)&(n.baseline_C_hz==0)&(n.baseline_D_hz==0)]
s=e[e.pre.isin(sp.index)&e.post.isin(av)]
print(s.assign(a=sp.baseline_A_hz.reindex(s.pre).values).sort_values('w').to_string())
# strongest edges from A-specific KC-like (rate<100) to any neuron with w>0 top posts
t=e[e.pre.isin(sp.index)&(e.w>0)].groupby('post').w.agg(['sum','count']).sort_values('sum',ascending=False).head(10);print(t)
print(sp.baseline_A_hz.describe())
