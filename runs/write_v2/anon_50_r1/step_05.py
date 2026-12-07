import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
ap=[655,1304,1657,3469,3505,3911,15063,18711,20970,23133,25548,28030,33097,42307,125397,129201,129664,129766,130104,142126]
oth=['baseline_B_hz','baseline_C_hz','baseline_D_hz']
a=n[(n.baseline_A_hz>0)&(n[oth].max(axis=1)==0)].index
s=e[e.pre.isin(a)&e.post.isin(av)&(e.w>0)].copy(); s['w']*=10
c=e[e.pre.isin(a)&e.post.isin(ap)&(e.w>0)].copy(); c['w']=0
d=pd.concat([s,c])[['pre','post','w']]
print(len(s),len(c))
summ,r=harness.forward(d); print(summ)
d.to_feather('cand05.feather')
