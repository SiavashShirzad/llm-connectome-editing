import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=n.set_index('idx').type
app=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
for nm,L in(('app',app),('av',av)):
    ids=n[n.type.isin(L)].idx
    print(nm,len(ids))
    s=e[e.post.isin(ids)]
    s=s.assign(pc=s.pre.map(n.set_index('idx')['class']))
    print(s.groupby('pc').w.agg(['count','sum','mean']))
    print(n[n.idx.isin(ids)].groupby('type')[['baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']].mean())
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD':print(o,(kc['baseline_%s_hz'%o]>0).sum(),kc['baseline_%s_hz'%o].sum())
