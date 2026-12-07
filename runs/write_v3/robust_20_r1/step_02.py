import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
b=kc[[f'baseline_{o}_hz' for o in 'ABCD']]
spec=b[(b.baseline_A_hz>0)&(b.baseline_B_hz==0)&(b.baseline_C_hz==0)&(b.baseline_D_hz==0)]
print(len(spec), spec.baseline_A_hz.describe()[['mean','max']].tolist())
ids=n[n.type.isin(av)].idx
ea=e[e.pre.isin(spec.index)&e.post.isin(ids)]
s=ea.groupby('pre').w.sum().sort_values(ascending=False)
print(len(s)); print(pd.concat([s.head(12),spec.loc[s.head(12).index].baseline_A_hz],axis=1))
m18=n[n.type=='MBON18'].idx
print(e[e.pre.isin(spec.index)&e.post.isin(m18)].w.describe())
