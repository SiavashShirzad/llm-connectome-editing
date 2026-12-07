import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('?').values
print(n[n.type=='lLN1_bc'][['consensus_nt','sign','baseline_odor_DM1_hz','baseline_odor_V_hz']].describe().loc[['count','mean']])
pn=n[n.type.fillna('').str.contains(r'PN$') & n.type.fillna('').str.contains('adPN|lPN|ilPN|vPN|l2PN|lvPN')]
print(len(pn),pn.superclass.value_counts().to_dict())
ep=e[e.post.isin(pn.idx)].copy()
ep['pt']=t[ep.pre.values];ep['hz']=n.baseline_odor_DM1_hz.values[ep.pre.values]
ep['c']=ep.w*ep.hz
g=ep.groupby('pt').agg(w=('w','sum'),c=('c','sum'),n=('w','size')).sort_values('c')
print(g.head(6));print(g.tail(14))
