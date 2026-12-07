import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');n=pd.read_feather('neurons.feather').set_index('idx')
s=json.load(open('stimuli.json'));pns=set(s['relay_neurons_idx'])
od=['baseline_odor_DM1_hz','baseline_odor_DA1_hz','baseline_odor_V_hz','baseline_odor_DL5_hz']
r=n[od];m=r.mean(axis=1)
for t in (100,200,300):
    c=set(r.index[(r>t).all(axis=1)]);print(t,len(c),'inPN',len(c&pns))
c=set(r.index[(r>200).all(axis=1)])
cc=e[e.pre.isin(c)&e.post.isin(c)];print('core edges',len(cc),cc.w.describe()[['mean','50%','max','min']].values)
# in-weight to core neurons: from where
ic=e[e.post.isin(c)];print('in-edges',len(ic),'from core %.2f'%ic.pre.isin(c).mean(),'from PN %.2f'%ic.pre.isin(pns).mean())
print('w sum from core',ic[ic.pre.isin(c)].w.sum(),'from nonhot',ic[~ic.pre.isin(c)].w.sum())
# PN fraction of edges onto core neurons by weight
print(ic.groupby(ic.pre.isin(pns)).w.sum().to_dict())
# non-PN core members: in-degree / out-degree
np_=list(c-pns);print(len(np_))
x=e[e.pre.isin(np_)];print('out w of nonPN core',x.w.describe()[['mean','max']].values)
