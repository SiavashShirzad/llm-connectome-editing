import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'];R=kc[['baseline_%s_hz'%o for o in 'ABCD']]
oth=R.iloc[:,1:].max(axis=1)
spec=kc.index[(R.iloc[:,0]>=10)&(R.iloc[:,0]>=3*oth)]
av=n.index[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])]
a=e[e.pre.isin(spec)&e.post.isin(av)].copy();a['w']=a.w*10
d=a[['pre','post','w']];d.to_feather('d08.feather')
summ,_=harness.forward(d);print(len(spec),len(d));print(summ)
