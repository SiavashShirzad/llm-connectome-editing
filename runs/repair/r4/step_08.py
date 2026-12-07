import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
ids=set(n[n.type=='lLN1_bc'].idx)
d=e[e.pre.isin(ids)&e.post.isin(ids)][['pre','post']].copy(); d['w']=0.0
print(len(d))
s,r=H.forward(d); print(s)
d.to_feather("d08.feather")
