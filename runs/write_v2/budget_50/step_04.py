import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
d=pd.read_feather('d03.feather')
kc=n[n['class']=='Kenyon_Cell'];R=kc[['baseline_%s_hz'%o for o in 'ABCD']]
spec=kc.index[(R.iloc[:,0]>=3)&(R.iloc[:,1:].max(axis=1)==0)]
m=e[e.pre.isin(spec)&e.post.isin(n.index[n.type=='MBON18'])].copy();m['w']=0
d=pd.concat([d,m[['pre','post','w']]]);d.to_feather('d04.feather')
summ,_=harness.forward(d);print(len(d));print(summ)
