import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
d=pd.read_feather('cand10.feather');c=d.groupby('pre').size()
x=d[d.pre.isin(set(c[c>=100].index))].reset_index(drop=True)
H.save_edit(x);print(len(x),x.pre.nunique(),x.w.abs().max())
