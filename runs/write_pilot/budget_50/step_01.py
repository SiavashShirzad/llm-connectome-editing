import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather'); e=pd.read_feather('edges.feather')
t=n.set_index('idx').type
avoid=['MBON01','MBON03','MBON04','MBON05','MBON06']; app=['MBON09','MBON11','MBON12','MBON13','MBON14']
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum())
a=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1)==0)]
print('A-only KC',len(a), a.baseline_A_hz.describe()[['mean','max']].tolist())
e['pt']=e.post.map(t); e['rt']=e.pre.map(t)
for g,l in (('avoid',avoid),('app',app)):
    s=e[e.pt.isin(l)&e.pre.isin(kc.idx)]
    print(g,len(s),s.w.describe()[['mean','min','max']].tolist(), s.groupby('pt').size().to_dict())
s=e[e.post.isin(n[n.type=='MBON14'].idx)]
print(s.groupby('rt').w.agg(['size','sum']))
sa=s[s.pre.isin(a.idx)];print('A-only->MBON14',len(sa),sa.w.sum())
print(e[e.pre.isin(a.idx)&e.pt.isin(avoid)].groupby('pt').size())
