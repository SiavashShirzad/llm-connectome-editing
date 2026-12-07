import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
sp=n[(n.baseline_A_hz>=10)&(n.baseline_B_hz==0)&(n.baseline_C_hz==0)&(n.baseline_D_hz==0)&(n.baseline_A_hz<150)]
s=e[e.pre.isin(sp.index)&e.post.isin(av)&(e.w>0)].copy()
print(len(sp),len(s))
s['w']=s.w*10
d=s[['pre','post','w']]
summ,rates=harness.forward(d);print(summ)
d.to_feather('d4.feather')
