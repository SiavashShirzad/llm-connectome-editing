import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].copy()
kc['o']=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
b=kc[(kc.o>0)&(kc.baseline_A_hz>=3*kc.o)]
s=e[e.pre.isin(b.index)&e.post.map(n.type).isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].copy(); s['w']*=10
print(len(s))
d=pd.read_feather('d08.feather'); d=pd.concat([d,s[['pre','post','w']]]); d.to_feather('d10.feather')
summ,r=harness.forward(d); print(summ)
