import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
indeg=set(e.post)
for k in [0,2,4,6,10]:
    c=f'trial_{k}_hz'; s=n[(n[c]>=100)&(~n.id.isin(indeg))]
    o=e[e.pre.isin(s.id)]
    print(k,len(s),len(o),o.w.sum(),o.w.abs().mean().round(1),(o.w>0).mean().round(2),o.post.nunique())
    # downstream rates
    d=n[n.id.isin(o.post)][c]; print('  post mean',d.mean().round(1))
