import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');nt=n.consensus_nt.values
ln=ts.str.match(r'^(lLN|v2LN|vLN)').values & (nt=='acetylcholine')
m=ln[e.pre.values]&(e.w.values>=15)
print(m.sum())
d=e[m][['pre','post']].copy(); d['w']=0
d.reset_index(drop=True).to_feather('d18.feather')
s,r=H.forward(d); print(s); np.save('r18.npy',np.asarray(r))
