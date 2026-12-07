import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
d=pd.read_feather('cand10.feather')
c=d.groupby('pre').size();k=set(c[c>=100].index)
x=d[d.pre.isin(k)&(d.w>=8)].copy();x['w']=(x.w*0.1).round(2)
print(len(x))
sm,r=H.forward(x);print(sm['pn_similarity'],sm['own_channel_hz'],sm['other_channels_hz'][:2],sm['control_similarity_to_unedited'])
x.to_feather('cand17.feather')
