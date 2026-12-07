import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');n=pd.read_feather('neurons.feather').set_index('idx')
od=['baseline_odor_DM1_hz','baseline_odor_DA1_hz','baseline_odor_V_hz','baseline_odor_DL5_hz']
r=n[od];print((r>0).sum().values, (r>150).sum().values)
common=r.index[(r>50).all(axis=1)];print('common>50',len(common))
c=set(common)
ec=e[e.post.isin(c)]
print('in-edges of common',len(ec),'from common',ec.pre.isin(c).mean(), 'exc frac',(ec.w>0).mean())
# top presyn of common by sum weight
g=ec.groupby('pre').w.agg(['sum','count']);g['rate']=r.loc[g.index].mean(axis=1)
print(g.sort_values('sum',ascending=False).head(10).to_string())
# out-degree stats of common neurons
eo=e[e.pre.isin(c)];print('out of common w',eo.w.describe()[['mean','50%','max']].values,(eo.w>0).mean())
# per-neuron rate vs out/in
