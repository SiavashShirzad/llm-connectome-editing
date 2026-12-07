import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');s=json.load(open('stimuli.json'))
pns=set(s['relay_neurons_idx'])
for k,v in s['odors'].items():
    d=v['driven_input_idx'];own=set(v['own_channel_relay_idx'])
    x=e[e.pre.isin(d)&e.post.isin(pns)]
    o=x[x.post.isin(own)];f=x[~x.post.isin(own)]
    print(k,'own',len(o),o.w.sum(),'nonown PN',len(f),f.w.sum(),'nposts',f.post.nunique(),f.w.describe()[['mean','50%','max']].values)
    y=e[e.pre.isin(d)&~e.post.isin(pns)]
    print('  nonPN targets',len(y),y.post.nunique(),'sum',y.w.sum(),'neg',(y.w<0).sum(),y.w.describe()[['mean','max','min']].values)
    ps=f.groupby('post').w.sum().sort_values(ascending=False);print('  top nonown PN',ps.head(4).to_dict())
