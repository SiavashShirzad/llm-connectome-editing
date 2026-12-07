import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
for k in [1,11,12,14]:
    c=f'trial_{k}_hz'; t=n.nlargest(6,c)[c].values; print(k,t, (n[c]>=150).sum())
# stimulated sets
sets={0:0,2:2,4:4,6:6,10:10}
indeg=e.groupby('post').size(); outdeg=e.groupby('pre').size()
for k in [0,2,4,6,10]:
    c=f'trial_{k}_hz'; s=n[(n[c]>=100)&(~n.id.isin(indeg.index))]
    print(k,len(s),s[c].mean().round(1),'outdeg',s.id.map(outdeg).mean().round(0))
# unique sensory? set overlap
