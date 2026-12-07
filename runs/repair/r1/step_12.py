import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.values;c=n['class'].values;nt=n.consensus_nt.values
pt=pd.Series(t[e.pre.values])
m=pt.str.match(r'lLN').values&(nt[e.pre.values]=='acetylcholine')&np.isin(c[e.post.values],['ALPN','ALLN'])
top=['lLN1_bc','lLN2X12','lLN2T_a','lLN2X04','lLN2X11','lLN2T_e']
m&=pt.isin(top).values
print(m.sum())
d=e[m][['pre','post']].copy();d['w']=0.0
s,r=H.forward(d);print(s)
d.to_feather('cand12.feather')
