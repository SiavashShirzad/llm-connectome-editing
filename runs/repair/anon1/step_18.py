import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
d=pd.read_feather('cand10.feather')
c=d.groupby('pre').size()
for t in (120,):
    k=set(c[c>=t].index);x=d[d.pre.isin(k)]
    sm,r=H.forward(x);print(t,len(k),len(x),sm['pn_similarity'],sm['own_channel_hz'],sm['other_channels_hz'][:2],sm['control_similarity_to_unedited'])
