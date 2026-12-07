import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
e=pd.read_feather("edges.feather")
d=pd.read_feather("d13.feather")
m=d.merge(e,on=['pre','post'],suffixes=('_n',''))
print(m.w.describe()[['50%','75%','max']].to_dict(), m.w.sum(), m[m.w>=10].w.sum(), (m.w>=10).sum())
d=m[m.w>=10][['pre','post','w_n']].rename(columns={'w_n':'w'})
s,r=H.forward(d); print(s)
d.to_feather("d15.feather")
