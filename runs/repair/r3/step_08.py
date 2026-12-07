import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')['type']
ids=set(n.idx[n.type=='lLN1_bc'])
m=e.pre.isin(ids)&e.post.isin(ids)
d=e[m][['pre','post','w']].copy();d['w']=(d.w*0.1).round()
d.to_feather("d08.feather")
s,r=H.forward(d);print(len(d));print(s)
