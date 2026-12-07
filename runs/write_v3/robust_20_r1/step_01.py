import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
m=n[n.type.isin(av+ap)]
print(m[['idx','type','consensus_nt']+[f'baseline_{o}_hz' for o in 'ABCD']].to_string())
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
ek=e[e.pre.isin(kc.index)&e.post.isin(m.idx)]
print(len(ek)); 
t=n.set_index('idx').type
ek=ek.assign(pt=ek.post.map(t))
print(ek.groupby('pt').w.agg(['count','sum','mean','max']))
kcA=kc[(kc.baseline_A_hz>0)]
print((kc[[f'baseline_{o}_hz' for o in 'ABCD']]>0).sum())
