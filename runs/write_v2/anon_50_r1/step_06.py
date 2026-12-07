import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
oth=['baseline_B_hz','baseline_C_hz','baseline_D_hz']
a=n[(n.baseline_A_hz>0)&(n[oth].max(axis=1)==0)].index
Ao=[30,120,296,390,484,486]
d0=pd.read_feather('cand05.feather')
u=e[e.pre.isin(Ao)&e.post.isin(a)&(e.w>0)].copy(); u['w']*=3
print(len(u))
d=pd.concat([d0,u[['pre','post','w']]])
summ,r=harness.forward(d); print(summ)
d.to_feather('cand06.feather')
