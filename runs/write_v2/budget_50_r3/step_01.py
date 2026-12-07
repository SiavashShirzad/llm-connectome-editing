import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum())
act=kc[(kc.baseline_A_hz>0)&(kc.baseline_B_hz==0)&(kc.baseline_C_hz==0)&(kc.baseline_D_hz==0)]
print('A-only KC',len(act), act.baseline_A_hz.describe().to_dict())
t=n.set_index('idx').type
for name,L in (('av',av),('ap',ap)):
    ids=n[n.type.isin(L)].idx
    s=e[e.post.isin(ids)&e.pre.isin(kc.idx)]
    print(name,len(s),s.w.describe().to_dict())
    s2=s[s.pre.isin(act.idx)];print(' fromAonly',len(s2),s2.w.sum())
print(n[n.type.isin(av)][['idx','type','baseline_A_hz']])
for m in av:
    ids=n[n.type==m].idx; s=e[e.post.isin(ids)]; print(m,s.groupby(s.pre.map(n.set_index('idx')['class'])).w.agg(['count','sum']).to_dict())
