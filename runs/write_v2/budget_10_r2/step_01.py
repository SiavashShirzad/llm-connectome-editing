import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum())
onlyA=kc[(kc.baseline_A_hz>0)&(kc.baseline_B_hz==0)&(kc.baseline_C_hz==0)&(kc.baseline_D_hz==0)]
print('onlyA',len(onlyA), onlyA.baseline_A_hz.describe()[['mean','max']].values)
avi=n[n.type.isin(av)].idx.values
ee=e[e.pre.isin(kc.idx)&e.post.isin(avi)]
print(len(ee), ee.w.describe()[['mean','min','max']].values)
print(ee.groupby('post').w.agg(['count','sum']).join(t.type))
eA=ee[ee.pre.isin(onlyA.idx)]
print('onlyA->av',len(eA),eA.w.sum())
ea=e[e.pre.isin(kc.idx)&e.post.isin(n[n.type.isin(ap)].idx)]
print('KC->ap',len(ea))
# other inputs to avoid MBONs
o=e[e.post.isin(avi)&~e.pre.isin(kc.idx)]; print(o.merge(n[['idx','class']],left_on='pre',right_on='idx').groupby('class').w.agg(['count','sum']))
