import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather'); e=pd.read_feather('edges.feather')
t=n.set_index('idx').type
kc=n[n['class']=='Kenyon_Cell']
a=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1)==0)]
d=pd.read_feather('d02.feather')
s=e[e.pre.isin(a.idx)&e.post.map(t).isin(['MBON14'])].copy(); s['w']=0
d=pd.concat([d,s[['pre','post','w']]]); print(len(d))
d.to_feather('d03.feather')
summ,r=harness.forward(d); print(summ)
