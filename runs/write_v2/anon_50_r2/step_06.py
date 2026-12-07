import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
e=pd.read_feather('edges.feather');d=pd.read_feather('d4.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
r=e[e.pre.isin([502,902])&e.post.isin(av)][['pre','post','w']].copy()
for f in (0.6,0.8):
    rr=r.copy();rr['w']=rr.w*f
    summ,_=harness.forward(pd.concat([d,rr]));print(f);print(summ.to_string())
