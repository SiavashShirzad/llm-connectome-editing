import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');s=json.load(open('stimuli.json'));n=pd.read_feather('neurons.feather')
pn=np.array(s['relay_neurons_idx']);pns=set(pn)
for k,v in s['odors'].items():
    d=v['driven_input_idx'];own=v['own_channel_relay_idx']
    x=e[e.pre.isin(d)]
    print(k,len(d),len(own),'out edges',len(x),'to own',x.post.isin(own).sum(),'to PN',x.post.isin(pns).sum(),'sumw own',x[x.post.isin(own)].w.describe()[['mean','min','max']].values, 'other',x.w.mean())
    print(x.post.value_counts().head(3).to_dict())
# inputs to PN
i=e[e.post.isin(pns)]
print('in-edges PN',len(i),i.w.describe()[['mean','min','max']].values, (i.w<0).mean())
print('PN presyn in PN', i.pre.isin(pns).mean())
# baseline firing high neurons
h=n[n.baseline_odor_DM1_hz>150].idx.values
print(len(h)); eh=e[e.post.isin(h)];print('in w of high',eh.w.describe()[['mean','50%','min','max']].values, (eh.w<0).mean())
print('high presyn high',eh.pre.isin(h).mean(), 'dist pn',eh.pre.isin(pns).mean())
