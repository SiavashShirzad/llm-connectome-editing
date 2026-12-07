import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
R=kc[[f'baseline_{o}_hz' for o in 'ABCD']];R.columns=list('ABCD')
o=R[['B','C','D']].max(axis=1)
selN=R.index[(R.A>=1)&(R.A>=2*o+1)]
selB=R.index[(R.A>=1)&(R.A>=1.5*o)&((R.A>=3)|(o==0))]
ids=n[n.type.isin(av)].idx; m18=n[n.type=='MBON18'].idx
d1=e[e.pre.isin(selN)&e.post.isin(ids)].copy(); d1['w']*=5
d2=e[e.pre.isin(selB)&e.post.isin(m18)].copy(); d2['w']=0
delta=pd.concat([d1,d2])[['pre','post','w']].reset_index(drop=True)
delta.to_feather('d11.feather')
s,r=harness.forward(delta); print(len(d1),len(d2)); print(s.round(2).to_string())
