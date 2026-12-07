import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
k=n[n['class']=='Kenyon_Cell']
a=(k.baseline_A_hz>0)&(k[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)==0)
ids=set(k.idx[a]);t=dict(zip(n.idx,n.type))
ee=e[e.pre.isin(ids)].copy();ee['t']=ee.post.map(t)
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON09','MBON11','MBON12','MBON13','MBON14']
up=ee[ee.t.isin(av)&(ee.w>0)].copy();up['w']*=10
dn=ee[ee.t.isin(ap)].copy();dn['w']=0
delta=pd.concat([up,dn])[['pre','post','w']]
print(len(up),len(dn))
s,r=harness.forward(delta);print(s)
delta.to_feather('d1.feather')
