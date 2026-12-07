import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
oth=['baseline_B_hz','baseline_C_hz','baseline_D_hz']
a=n[(n.baseline_A_hz>0)&(n[oth].max(axis=1)==0)].index
import sys
K=float(sys.argv[1]) if len(sys.argv)>1 else 5
s=e[e.pre.isin(a)&e.post.isin(av)&(e.w>0)].copy()
s['w']=s.w*K
d=s[['pre','post','w']]
print(len(d))
summ,r=harness.forward(d)
print(summ)
