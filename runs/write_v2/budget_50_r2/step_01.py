import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum(), kc['baseline_%s_hz'%o].mean())
act=lambda o:kc['baseline_%s_hz'%o]>0
only=kc[act('A')&~act('B')&~act('C')&~act('D')]
print('A-only KCs',len(only))
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
for grp in (av,ap):
  m=n[n.type.isin(grp)]
  s=e[e.post.isin(m.idx)&e.pre.isin(kc.idx)]
  print(grp[0],len(m),len(s),s.w.describe()[['mean','max']].tolist())
  print(m[['idx','type','baseline_A_hz']].values.tolist()[:6])
  s2=s[s.pre.isin(only.idx)];print(' from A-only',len(s2),s2.w.sum())
