import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
d7=pd.read_feather('cand07.feather')
e=pd.read_feather('edges.feather')
m=d7.merge(e,on=['pre','post'],suffixes=('','_o'))
# keep unit-boost edges (x3, pre PNs) fully; keep avoid edges only if original w>=8
keep=(m.w/m.w_o<5)|(m.w_o>=8)
d=m[keep][['pre','post','w']]
print(len(d))
summ,r=harness.forward(d); print(summ)
d.to_feather('cand08.feather')
