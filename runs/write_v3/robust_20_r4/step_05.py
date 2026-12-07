import pandas as pd
n=pd.read_feather('neurons.feather');t=n.set_index('idx')
k=t[t['class']=='Kenyon_Cell']
o=k[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1)
for f in [0,1,3,6]:
  sel=k[(k.baseline_A_hz>0)&(o<=f)]; print(f,len(sel))
print(((k.baseline_A_hz>0)&(k.baseline_B_hz>0)).sum())
