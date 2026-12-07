import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
k=n[n['class']=='Kenyon_Cell'].set_index('idx')
cnt=sum((k['baseline_%s_hz'%o]>0).astype(int) for o in 'BCD')
A=k.baseline_A_hz>0
ids=set(k.index[A&(cnt<=1)&(k.baseline_D_hz==0)]);t=dict(zip(n.idx,n.type))
ee=e[e.pre.isin(ids)].copy();ee['t']=ee.post.map(t)
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
up=ee[ee.t.isin(av)&(ee.w>0)].copy();up['w']*=10
dn=ee[ee.t.isin(['MBON14','MBON09','MBON11','MBON12','MBON13'])].copy();dn['w']=0
delta=pd.concat([up,dn])[['pre','post','w']]
print(len(ids),len(up),len(dn))
s,r=harness.forward(delta);print(s)
delta.to_feather('d4.feather')
