import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
ty=n.type.fillna('')
isPN=ty.str.contains('PN')&~ty.str.contains('LN')
ln=set(n[ty.str.startswith('lLN')&(n.sign==1)].idx)
d=e[e.pre.isin(ln)&e.post.isin(set(n[isPN].idx))][['pre','post']].copy(); d['w']=0.0
print(len(d), isPN.sum())
s,r=H.forward(d); print(s)
d.to_feather("d13.feather"); np.save("r13.npy",np.asarray(r))
