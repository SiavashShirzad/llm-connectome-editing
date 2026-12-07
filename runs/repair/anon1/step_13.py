import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
d=pd.read_feather('cand10.feather').iloc[:1].copy()
sm,r=H.forward(d);print(sm['control_similarity_to_unedited'],sm['pn_similarity'])
