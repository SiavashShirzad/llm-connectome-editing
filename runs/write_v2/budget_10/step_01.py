import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx').type
kc=n[n['class']=='Kenyon_Cell'].idx
mb=n[n['class']=='MBON']
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
k=e[e.pre.isin(kc)&e.post.isin(mb.idx)].copy();k['pt']=k.post.map(t)
print(k.groupby('pt').w.agg(['count','sum','max']).loc[ap+av])
a=n.set_index('idx')
kk=a.loc[kc,['baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']]
print((kk>0).sum(), (kk.baseline_A_hz>0).sum())
