import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
d=pd.read_feather("d10.feather")
s,r=H.forward(d)
r=np.asarray(r); print(r.shape)
np.save("r10.npy",r)
