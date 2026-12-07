import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');nt=n.consensus_nt.values
ln=ts.str.match(r'^(lLN|v2LN|vLN|il3LN)').values & (nt=='acetylcholine')
tgt=ts.str.match(r'^(lLN|v2LN|vLN|il3LN|l2LN|APL|ALBN)').values | ts.str.contains(r'(?:lPN|adPN|ilPN|lvPN)$').values&~ts.str.startswith(('LH','WED','CB','M_')).values
m=ln[e.pre.values]&tgt[e.post.values]
print(m.sum())
d=e[m][['pre','post']].copy(); d['w']=0
d.reset_index(drop=True).to_feather('d11.feather')
s,r=H.forward(d); print(s); np.save('r11.npy',np.asarray(r))
