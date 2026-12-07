import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ind=n.id.map(e.groupby('post').size()).fillna(0)
n['ind']=ind
T=[f'trial_{k}_hz' for k in range(8)]
g=n[(n.trial_3_hz>100)&(n.ind>300)];print(g[T].round(0).values.tolist(),g.ind.tolist())
h=n.nlargest(2,'trial_2_hz');print(h[T].round(0).values.tolist())
# do hubs receive from GF pair?
gi=set(g.id);hi=set(h.id)
print(e[e.pre.isin(gi)&e.post.isin(hi)].values.tolist(), e[e.pre.isin(hi)&e.post.isin(gi)].values.tolist())
