import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.values;c=n['class'].values
m=(t[e.pre.values]=='lLN1_bc')
x=e[m];print(m.sum(),x.w.describe()[['mean','50%','max']].to_dict(), pd.Series(c[x.post.values]).value_counts().head(4).to_dict())
o=e[(t[e.pre.values]=='lLN2T_a')];print(len(o),o.w.mean())
print(n[n.type=='lLN1_bc'].consensus_nt.value_counts().to_dict(), n[n.type=='lLN1_bc'].baseline_odor_DM1_hz.mean())
d=x[['pre','post']].copy();d['w']=0.0
s,r=H.forward(d);print(s)
