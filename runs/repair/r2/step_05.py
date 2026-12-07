import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');t=ts.values
nt=n.consensus_nt.values
ln=ts.str.match(r'^(lLN|v2LN|vLN|il3LN)').values & (nt=='acetylcholine')
tgt=ts.str.match(r'^(lLN|v2LN|vLN|il3LN|l2LN|APL|ALBN)|(lPN|adPN|ilPN|lvPN)$').values
m=ln[e.pre.values]&tgt[e.post.values]
print(m.sum(), ts[ln].nunique())
d=e[m][['pre','post']].copy(); d['w']=0
d.reset_index(drop=True).to_feather('d05.feather')
s,r=H.forward(d); print(s)
