import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx')
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum(), kc['baseline_%s_hz'%o].mean())
m=n[n['class']=='MBON'];print(m[['idx','type','sign','baseline_A_hz','baseline_B_hz']].to_string())
