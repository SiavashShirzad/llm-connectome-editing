import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].copy()
o=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
for k in [0,2,5]:
  s=kc[(kc.baseline_A_hz>0)&(o<=k)&(kc.baseline_A_hz>2*o)];print(k,len(s))
s=kc[(kc.baseline_A_hz>0)&(o==0)];print(s.type.value_counts().to_dict())
print(kc[kc.baseline_A_hz>0].type.value_counts().to_dict())
