import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.values;c=n['class'].values;nt=n.consensus_nt.values
pt=t[e.pre.values]
m=pd.Series(pt).str.match(r'lLN').values&(nt[e.pre.values]=='acetylcholine')&np.isin(c[e.post.values],['ALPN','ALLN'])
print(m.sum(), pd.Series(pt[m]).value_counts().head(8).to_dict())
d=e[m][['pre','post']].copy();d['w']=0.0
s,r=H.forward(d);print(s)
