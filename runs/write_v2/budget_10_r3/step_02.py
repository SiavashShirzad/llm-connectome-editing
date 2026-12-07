import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell']
A=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]==0).all(axis=1)]
print(A.baseline_A_hz.describe().round(1).to_dict())
ea=e[e.pre.isin(A.index)]
for nm,g in(('ap',ap),('av',av)):
    s=ea[ea.post.isin(n.index[n.type.isin(g)])]
    print(nm,len(s),s.w.sum(),s.groupby('post').w.sum().to_dict())
# per-KC total approach weight for A-specific
s=ea[ea.post.isin(n.index[n.type.isin(ap)])].groupby('pre').w.sum()
print(s.describe().round(1).to_dict())
