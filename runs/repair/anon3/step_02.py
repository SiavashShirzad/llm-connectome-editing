import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather')
pn=set(s['relay_neurons_idx'])
od=['DM1','DA1','V','DL5']; B=n[[f'baseline_odor_{o}_hz' for o in od]]
mn=B.min(axis=1)
hi=mn[mn>250].index
print('hi all-odor >250Hz',len(hi), 'in PN',len(set(hi)&pn))
drv=set(); [drv.update(s['odors'][k]['driven_input_idx']) for k in s['odors']]
print('driven',len(drv),'hi&driven',len(set(hi)&drv))
H=set(hi)
eo=e[e.pre.isin(H)]; print('out edges',len(eo),'to PN',eo.post.isin(pn).sum(),'to hi',eo.post.isin(H).sum())
ei=e[e.post.isin(H)]; print('in edges',len(ei),'from drv',ei.pre.isin(drv).sum(),'from PN',ei.pre.isin(pn).sum(),'from hi',ei.pre.isin(H).sum())
print(ei.w.describe()[['mean','min','max']].values, (ei.w>0).mean())
print('hi->PN w stats',eo[eo.post.isin(pn)].w.describe()[['mean','min','max']].values)
print('hi->hi w',eo[eo.post.isin(H)].w.describe()[['mean','min','max']].values)
# rate distribution
print(B.mean(axis=1).describe(percentiles=[.5,.9,.99]).values)
print((mn>100).sum(),(mn>50).sum())
