import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather("neurons.feather")
d=pd.read_feather("d13.feather")
t=n.set_index('idx').type
d=d[d.pre.map(t)=='lLN1_bc']
print(len(d))
s,r=H.forward(d); print(s)
d.to_feather("d14.feather")
