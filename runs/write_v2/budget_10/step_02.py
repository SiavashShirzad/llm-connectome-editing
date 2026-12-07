import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx').type
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
B=kc[['baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']]
Aonly=B[(B.baseline_A_hz>0)&(B.baseline_B_hz==0)&(B.baseline_C_hz==0)&(B.baseline_D_hz==0)]
print(len(Aonly), Aonly.baseline_A_hz.describe()[['mean','max']].tolist())
for c in ['baseline_B_hz','baseline_C_hz','baseline_D_hz']:
    print(c,((B[c]>0)&(B.baseline_A_hz==0)).sum())
S=Aonly.index
for m in ['MBON01','MBON05','MBON03','MBON06','MBON11']:
    k=e[e.pre.isin(S)&(e.post.map(t)==m)];print(m,len(k),k.w.sum())
