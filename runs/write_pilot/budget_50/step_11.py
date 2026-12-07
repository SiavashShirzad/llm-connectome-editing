import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx')
d=pd.read_feather('d10.feather')
d=d[~d.post.map(n.type).isin(['MBON01','MBON03','MBON04','MBON05'])]
print(len(d)); d.to_feather('d11.feather')
summ,r=harness.forward(d); print(summ)
