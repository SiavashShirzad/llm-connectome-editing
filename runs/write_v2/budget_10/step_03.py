import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx').type
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
B=kc[['baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']]
S=B[(B.baseline_A_hz>0)&(B.baseline_B_hz==0)&(B.baseline_C_hz==0)&(B.baseline_D_hz==0)].index
pt=e.post.map(t)
up=e[e.pre.isin(S)&pt.isin(['MBON01','MBON05','MBON06'])].copy();up['w']*=10
dn=e[e.pre.isin(S)&pt.isin(['MBON11','MBON12'])].copy();dn['w']=0
delta=pd.concat([up,dn])[['pre','post','w']]
print(len(delta))
s,r=harness.forward(delta);print(s)
delta.to_feather('d03.feather')
