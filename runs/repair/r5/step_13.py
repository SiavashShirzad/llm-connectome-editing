import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=['lLN1_bc','lLN1_a','lLN2T_a','lLN2T_c','lLN2T_e','lLN2X04','lLN2X05','lLN2X11','lLN2X12']
t=n.type.fillna('?')
olf=t.str.contains(r'PN')&t.str.endswith('PN')
tgt=n.idx[olf].values
d=e[e.pre.isin(n.idx[n.type.isin(T)])&e.post.isin(tgt)][['pre','post','w']].copy(); print(len(d)); d['w']=0.0
s,r=H.forward(d); print(s)
