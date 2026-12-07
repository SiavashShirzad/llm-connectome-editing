import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
sp=n[(n.baseline_A_hz>=3)&(n.baseline_A_hz<150)&(n.baseline_B_hz<=1)&(n.baseline_C_hz<=1)&(n.baseline_D_hz<=1)]
s=e[e.pre.isin(sp.index)&e.post.isin(av)&(e.w>0)][['pre','post','w']].copy();s['w']*=10
r=e[e.pre.isin([502,902])&e.post.isin(av)][['pre','post','w']].copy();r['w']*=0.68
d=pd.concat([s,r]);print(len(sp),len(d),flush=True)
summ,_=harness.forward(d);print(summ.to_string(),flush=True)
d.to_feather('d9.feather')
