import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=['lLN1_bc','lLN1_a','lLN2T_a','lLN2T_c','lLN2T_e','lLN2X04','lLN2X05','lLN2X11','lLN2X12']
t=n.type.fillna('?')
tgt=n.idx[t.str.contains(r'PN|LN|ORN')].values
d=e[e.pre.isin(n.idx[n.type.isin(T)])&e.post.isin(tgt)][['pre','post','w']].copy()
print(d.w.describe()[['25%','50%','75%']].to_dict())
d=d[d.w>=d.w.median()]; print(len(d)); d['w']=0.0
s,r=H.forward(d); print(s)
