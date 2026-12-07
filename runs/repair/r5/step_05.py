import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('?').values
L=n.idx[n.type=='lLN1_bc'].values
i=e[e.post.isin(L)].copy();i['pt']=t[i.pre.values];i['hz']=n.baseline_odor_DM1_hz.values[i.pre.values]
print(i.groupby('pt').agg(w=('w','sum'),n=('w','size'),hz=('hz','mean')).sort_values('w').iloc[list(range(4))+list(range(-8,0))])
print(i.w.describe()[['count','mean','max']].to_dict())
o=e[e.pre.isin(L)].copy();o['qt']=t[o.post.values]
print(len(o),o.w.describe()[['mean','max']].to_dict())
print(o.groupby('qt').w.agg(['sum','size']).sort_values('sum').tail(8))
# is lLN1_bc driven by other stimuli?
print(n[n.type=='lLN1_bc'][['baseline_giant_fibre_hz','baseline_backward_walk_hz']].mean().to_dict())
