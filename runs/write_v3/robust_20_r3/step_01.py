import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ty=n.set_index('idx').type
app=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell']
for c in 'ABCD': pass
act=kc[['idx','baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']]
print((act.iloc[:,1:]>0).sum().tolist())
sel=act[(act.baseline_A_hz>0)&(act.baseline_B_hz==0)&(act.baseline_C_hz==0)&(act.baseline_D_hz==0)]
print(len(sel))
m=n[n['class']=='MBON'];mi=m[m.type.isin(app+av)]
print(mi.groupby('type').idx.apply(list).to_dict())
ee=e[e.pre.isin(kc.idx)&e.post.isin(mi.idx)].copy();ee['t']=ee.post.map(ty)
print(ee.groupby('t').w.agg(['count','sum','mean']))
es=ee[ee.pre.isin(sel.idx)];print(es.groupby('t').w.agg(['count','sum']))
print(n[n['class']=='MBON'].baseline_A_hz.describe())
