import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
print(e.w.describe().to_dict())
e['ps']=n.sign.values[e.pre.values]
print(pd.crosstab(np.sign(e.w),e.ps))
print(e.w.abs().sort_values().tail(8).values)
orn=n[n.type.fillna('').str.startswith('ORN_')]
print(len(orn))
eo=e[e.pre.isin(orn.idx)].copy();eo['pt']=n.type.values[eo.post.values];eo['pre_t']=n.type.values[eo.pre.values]
print(eo.groupby('pt').w.agg(['sum','count']).sort_values('sum').tail(12))
print(eo.w.describe())
