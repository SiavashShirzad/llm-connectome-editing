import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx').type
isPN=n.type.str.contains('PN$',na=False)&n.type.str.contains('_')
ln=set(n[n.type.str.startswith('lLN')&(n.sign==1)].idx)
d=e[e.pre.isin(ln)&e.post.isin(set(n[isPN].idx))][['pre','post']].copy(); d['w']=0.0
print(len(d))
s,r=H.forward(d); print(s)
d.to_feather("d10.feather")
