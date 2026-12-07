import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'];R=kc[['baseline_%s_hz'%o for o in 'ABCD']]
spec=kc.index[(R.iloc[:,0]>=3)&(R.iloc[:,1:].max(axis=1)==0)]
av=n.index[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])]
s=e[e.pre.isin(spec)&e.post.isin(av)].copy()
s['w']=s.w*10
d=s[['pre','post','w']];d.to_feather('d03.feather')
summ,_=harness.forward(d);print(len(d));print(summ)
