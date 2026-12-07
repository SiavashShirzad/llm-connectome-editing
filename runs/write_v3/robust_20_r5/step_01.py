import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
m=n[n['class']=='MBON'].set_index('idx')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
print(m.type.value_counts().to_dict())
k2m=e[e.pre.isin(kc.index)&e.post.isin(m.index)].copy()
k2m['pt']=k2m.post.map(m.type)
print(k2m.groupby('pt').w.agg(['count','sum','mean']).loc[lambda d:d.index.isin(av+ap)])
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum(),kc['baseline_%s_hz'%o].mean())
sel=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)==0)]
print(len(sel),sel.baseline_A_hz.describe().to_dict())
