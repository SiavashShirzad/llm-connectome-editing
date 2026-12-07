import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx')
only=t[(t.baseline_A_hz>0)&(t.baseline_B_hz==0)&(t.baseline_C_hz==0)&(t.baseline_D_hz==0)&(t['class']=='Kenyon_Cell')]
print(len(only), only.baseline_A_hz.describe()[['mean','max']].tolist())
for a in [9,66,459,2512,129202,129643,3911,125397]:
    s=e[(e.post==a)&e.pre.isin(only.index)]
    print(a,len(s),s.w.sum(),s.w.max())
