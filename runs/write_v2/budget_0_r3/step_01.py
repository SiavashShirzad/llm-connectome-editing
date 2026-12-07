import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=n.set_index('idx')
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum(), kc['baseline_%s_hz'%o].mean())
mb=n[n['class']=='MBON']; print(mb.groupby('type')[['baseline_A_hz','baseline_B_hz']].mean().T.round(1).to_string())
ids=set(mb.idx)
em=e[e.post.isin(ids)].copy(); em['pt']=em.post.map(T.type); em['prc']=em.pre.map(T['class'])
print(em.groupby(['pt','prc']).w.agg(['count','sum','mean']).to_string())
