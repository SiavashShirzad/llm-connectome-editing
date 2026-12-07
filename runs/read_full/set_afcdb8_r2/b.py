import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
indeg=set(e.post);n['src']=~n.id.isin(indeg)
outd=e.groupby('pre').size();n['out']=n.id.map(outd).fillna(0)
print(n.src.sum())
for k in range(16):
    x=n[f'trial_{k}_hz'];m=n.src&(x>50)
    print(k,m.sum(),round(x[m].mean(),1),(x>0).sum(),round(x.max()),n.out[m].median() if m.sum() else 0)
