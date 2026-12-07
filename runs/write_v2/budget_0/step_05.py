import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
A=n.index[n.type.isin(av)]
r=n[n['class']=='Kenyon_Cell']
a=(r.baseline_A_hz>=3)&(r[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]==0).all(axis=1)
s=e[e.pre.isin(r.index[a])&e.post.isin(A)].copy();s['w']*=10
t=e[(e.pre.isin([66,2512]))&(e.post.isin([125397,3911]))].copy();t['w']*=10
d=pd.concat([s,t])[['pre','post','w']].reset_index(drop=True)
print(len(d),a.sum());print(t)
harness.save_edit(d)
