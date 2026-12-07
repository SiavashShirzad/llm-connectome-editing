import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
e=pd.read_feather('edges.feather')
d=pd.read_feather('delta14.feather')
o=e.set_index(['pre','post']).w.reindex(pd.MultiIndex.from_frame(d[['pre','post']])).values
print(np.percentile(o,[10,25,50,75,90]))
d=d[o>=20].copy(); print(len(d))
summ,rates=H.forward(d); print(summ)
np.save('rates15.npy',np.asarray(rates)); d.to_feather('delta15.feather')
