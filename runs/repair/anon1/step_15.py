import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
d=pd.read_feather('cand10.feather')
d['w']=(d.w*0.3)
sm,r=H.forward(d);print(sm['pn_similarity'],sm['own_channel_hz'],sm['other_channels_hz'][:2],sm['control_similarity_to_unedited'])
print(type(r), getattr(r,'shape',None), list(r.keys()) if isinstance(r,dict) else getattr(r,'columns',None))
