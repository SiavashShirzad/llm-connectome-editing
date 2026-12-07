import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
d=pd.read_feather('d05.feather')
s,r=H.forward(d); print(s['pn_similarity']); np.save('r05.npy',np.asarray(r))
print(np.asarray(r).shape)
