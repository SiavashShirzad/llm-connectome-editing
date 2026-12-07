import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
for t in av+ap:
    ids=n.index[n.type==t];print(t,list(ids),n.loc[ids,['baseline_A_hz','baseline_B_hz']].values.tolist())
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD':print(o,(kc['baseline_%s_hz'%o]>0).sum(),kc['baseline_%s_hz'%o].sum())
sub=e[e.pre.isin(kc.index)&e.post.isin(n.index[n.type.isin(av)])]
print(len(sub),sub.w.describe())
