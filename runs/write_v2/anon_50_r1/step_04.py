import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
s=e[e.pre.isin([502,902])&e.post.isin(av)].copy(); s['w']=s.w*0.5
print(len(s)); print(harness.forward(s[['pre','post','w']])[0])
