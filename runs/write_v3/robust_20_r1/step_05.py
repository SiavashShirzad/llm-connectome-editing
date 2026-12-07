import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
b=kc[[f'baseline_{o}_hz' for o in 'ABCD']]
spec=b[(b.baseline_A_hz>=1)&(b.baseline_B_hz==0)&(b.baseline_C_hz==0)&(b.baseline_D_hz==0)]
ids=n[n.type.isin(av)].idx
d1=e[e.pre.isin(spec.index)&e.post.isin(ids)].copy(); d1['w']*=10
m18=n[n.type=='MBON18'].idx
d2=e[e.pre.isin(spec.index)&e.post.isin(m18)].copy(); d2['w']=0
delta=pd.concat([d1,d2])[['pre','post','w']].reset_index(drop=True)
delta.to_feather('d05.feather')
s,r=harness.forward(delta); print(len(d1),len(d2)); print(s.round(2).to_string())
