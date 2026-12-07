import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
L=set(n.idx[n.type=='lLN1_bc'])
m=e.pre.isin(L)&e.post.isin(L)
print(m.sum(), e.w[m].describe()[['min','50%','max']].to_dict())
d=e[m][['pre','post','w']].copy(); d['w']=(d.w/10).round()
s,r=H.forward(d); print(s)
