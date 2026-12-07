import pandas as pd, numpy as np, json
e=pd.read_feather('edges.feather');n=pd.read_feather('neurons.feather').set_index('idx')
s=json.load(open('stimuli.json'));pns=set(s['relay_neurons_idx'])
d=pd.read_feather('cand10.feather')
hubs=d.pre.unique()
od=['baseline_odor_DM1_hz','baseline_odor_DA1_hz','baseline_odor_V_hz','baseline_odor_DL5_hz']
h=n.loc[hubs]
print(h[od+['baseline_giant_fibre_hz','baseline_backward_walk_hz']].describe().loc[['mean','min','50%','max']].round(0).to_string())
# edges edited whose post is active in giant fibre
g=n.baseline_giant_fibre_hz
print('edits to PNs active in GF',(g.loc[d.post.values]>0).sum(), 'w-sum',d.w.size)
print('PNs active in GF',(g.loc[list(pns)]>0).sum(),'rate',g.loc[list(pns)].mean())
