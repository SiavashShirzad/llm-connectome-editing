import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
aid=n.index[n.type.isin(av)]
kc=n.index[n['class']=='Kenyon_Cell']
r=n.loc[kc]
a=(r.baseline_A_hz>0)&(r[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]==0).all(axis=1)
print(r.baseline_A_hz[a].describe())
ak=r.index[a]
s=e[e.pre.isin(ak)&e.post.isin(aid)]
print(len(s),s.w.describe())
print(s.groupby('post').w.agg(['count','sum']))
print(n.loc[aid,['type','baseline_A_hz']].T.iloc[:, :3])
# all-KC edges to avoid MBONs weights
t=e[e.pre.isin(kc)&e.post.isin(aid)];print(t.w.describe())
