import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
act={o:set(kc.index[kc['baseline_%s_hz'%o]>0]) for o in 'ABCD'}
spec=act['A']-act['B']-act['C']-act['D']
print(len(spec), len(act['A']&act['B']&act['C']&act['D']))
print(kc.loc[list(spec)].filter(like='baseline').describe().loc[['mean','max']])
m18=n[n.type=='MBON18'].idx.tolist();print(m18)
av=n[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].idx
a=e[e.post.isin(m18)&e.pre.isin(kc.index)]
print('KC->MBON18 total w by spec',a[a.pre.isin(spec)].w.sum(),a.w.sum(), a[a.pre.isin(act['A'])].w.sum())
b=e[e.post.isin(av)&e.pre.isin(spec)]
print('spec->av',len(b),b.w.sum(), b.groupby('post').w.agg(['count','sum']))
# all KC inputs to av in A-active
c=e[e.post.isin(av)&e.pre.isin(act['A'])];print('Aact->av',len(c),c.w.sum())
