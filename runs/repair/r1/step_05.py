import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
R=n[['baseline_odor_DM1_hz','baseline_odor_DA1_hz','baseline_odor_V_hz','baseline_odor_DL5_hz']].mean(axis=1).values
n['R']=R
act=R>1
print(act.sum(), n[act].groupby('superclass').size().sort_values(ascending=False).head(8).to_dict())
print(n[act].groupby('class').size().sort_values(ascending=False).head(12).to_dict())
# active-presynaptic drive onto each neuron
e['d']=e.w*R[e.pre.values]
d=e.groupby('post').d.sum()
hi=n.index[R>150]
print('hi mean drive',d.reindex(hi).mean(),'all active mean',d.reindex(n.index[act]).mean())
# edges from active neurons: by pre class -> fraction of exc drive onto hi
h=e[e.post.isin(hi)&(e.d>0)]
print(h.groupby(n['class'].values[h.pre.values]).d.sum().sort_values(ascending=False).head(10))
print(n[n.R>150].groupby('class').size().sort_values(ascending=False).head(8))
