import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=['lLN1_bc','lLN1_a','lLN2T_a','lLN2T_c','lLN2T_e','lLN2X04','lLN2X05','lLN2X11','lLN2X12']
t=n.type.fillna('?')
tgt=n.idx[t.str.contains(r'PN|LN|ORN')].values
d=e[e.pre.isin(n.idx[n.type.isin(T)])&e.post.isin(tgt)&(e.w>=10)][['pre','post','w']].copy(); d['w']=0.0
H.save_edit(d); print(len(d))
