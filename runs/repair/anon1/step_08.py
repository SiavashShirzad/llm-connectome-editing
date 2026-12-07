import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
e=pd.read_feather('edges.feather')
d=e[e.w<0].copy(); d['w']=d.w*3
s,r=H.forward(d); print(s)
