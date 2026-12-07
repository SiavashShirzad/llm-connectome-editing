import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
R=n.baseline_odor_DM1_hz.values
e['d']=e.w.values*R[e.pre.values]
pn=n.index[(n['class']=='ALPN')&(~n.type.str.startswith('DM1'))]
t=e[e.post.isin(pn)]
g=t.groupby([n['class'].values[t.pre.values],np.sign(t.w.values)]).d.sum().sort_values()
print(g.head(6)); print(g.tail(6))
# by pre type top
g2=t.groupby(n.type.values[t.pre.values]).d.sum().sort_values()
print(g2.head(6)); print(g2.tail(8))
