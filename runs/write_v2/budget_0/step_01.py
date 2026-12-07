import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
for nm,l in(('av',av),('ap',ap)):
    ids=n.index[n.type.isin(l)];print(nm,len(ids))
    s=e[e.post.isin(ids)];s=s.assign(pc=n.loc[s.pre,'class'].values)
    print(s.groupby('pc').w.agg(['count','sum']))
kc=n.index[n['class']=='Kenyon_Cell']
r=n.loc[kc,['baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']]
print((r>0).sum());
a=(r.baseline_A_hz>0)&(r.drop(columns='baseline_A_hz')==0).all(axis=1);print('A-only KC',a.sum())
print(n.loc[kc[a.values],'type'].value_counts().head())
