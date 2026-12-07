import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell']
A=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]==0).all(axis=1)]
N=int(sys.argv[1]) if len(sys.argv)>1 else 25
top=A.sort_values('baseline_A_hz',ascending=False).index[:N]
s=e[e.pre.isin(top)]
d_av=s[s.post.isin(n.index[n.type.isin(av)])].assign(w=lambda x:x.w*10)
d_ap=s[s.post.isin(n.index[n.type.isin(ap)])].assign(w=0.0)
delta=pd.concat([d_av,d_ap])[['pre','post','w']]
print(len(delta))
summary,rates=harness.forward(delta)
print(summary)
delta.to_feather('delta_try.feather')
