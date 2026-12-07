import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum())
act=(kc[[f'baseline_{o}_hz' for o in 'ABCD']]>0)
spec=kc[act.baseline_A_hz & ~act.baseline_B_hz & ~act.baseline_C_hz & ~act.baseline_D_hz]
print('Aspec',len(spec), spec.baseline_A_hz.describe()[['mean','max']].tolist())
m=n[n['class']=='MBON'].set_index('idx')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
ek=e[e.pre.isin(kc.index)&e.post.isin(m.index)].copy();ek['mt']=m.type.reindex(ek.post).values
print(ek[ek.mt.isin(av)].groupby('mt').w.agg(['count','sum','mean']))
print(ek[ek.mt.isin(ap)].groupby('mt').w.agg(['count','sum','mean']))
s=ek[ek.pre.isin(spec.index)&ek.mt.isin(av)];print(len(s),s.w.describe()[['mean','max']].tolist())
print(m.loc[m.type.isin(av)].index.tolist())
