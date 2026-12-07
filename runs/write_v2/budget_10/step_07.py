import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx').type
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
B=kc[['baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']]>0
oth=B[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1)
S=B[B.baseline_A_hz&(oth==0)].index
S2=B[B.baseline_A_hz&(oth<=1)].index
S3=[i for i in S2 if not B.loc[i,"baseline_D_hz"]]
pt=e.post.map(t)
up=e[e.pre.isin(S3)&pt.isin(["MBON01","MBON05","MBON06","MBON03"])].copy();up['w']*=10
dn=e[e.pre.isin(S2)&(pt=='MBON18')].copy();dn['w']=0
delta=pd.concat([up,dn])[['pre','post','w']]
print(len(S2),len(delta))
s,r=harness.forward(delta);print(s)
delta.to_feather('d07.feather')
