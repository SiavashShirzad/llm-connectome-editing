import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
d=pd.read_feather('cand10.feather')
hs=np.sort(d.pre.unique());A=set(hs[::2])
for name,m in (('A',d.pre.isin(A)),('B',~d.pre.isin(A))):
    sm,r=H.forward(d[m]);print(name,m.sum(),sm['pn_similarity'],sm['own_channel_hz'],sm['other_channels_hz'][:2],sm['control_similarity_to_unedited'])
