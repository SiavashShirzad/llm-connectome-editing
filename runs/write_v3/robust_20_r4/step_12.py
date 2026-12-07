import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx')
k=t[t["class"]=="Kenyon_Cell"];o=k[["baseline_B_hz","baseline_C_hz","baseline_D_hz"]].sum(axis=1);only=k[(k.baseline_A_hz>0)&(o<=6)&(k.baseline_A_hz>=2*o)].index
up=e[e.post.isin([9,129643,459,129202,66,2512,129203,130335,131995,133734])&e.pre.isin(only)].copy(); up['w']*=10
dn=e[e.post.isin([3911,125397])&e.pre.isin(only)].copy(); dn['w']=0
d=pd.concat([up,dn])[['pre','post','w']]; print(len(d))
s,r=harness.forward(d); print(s.iloc[[0,4,8,6,7,10,11]].to_string()); print(type(r), getattr(r,"columns",None)); r.to_pickle("r12.pkl")
d.to_feather('cand8.feather')
