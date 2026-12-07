import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
d6=pd.read_feather('cand06.feather')
e=pd.read_feather('edges.feather')
m=d6.merge(e,on=['pre','post'],suffixes=('','_o'))
d=m[m.w!=0][['pre','post','w']]   # drop approach cuts
print(len(d))
summ,r=harness.forward(d); print(summ)
d.to_feather('cand07.feather')
