import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[c for c in n.columns if c.startswith('trial')]
indeg=e.groupby('post').size();outdeg=e.groupby('pre').size()
n['ind']=n.id.map(indeg).fillna(0);n['out']=n.id.map(outdeg).fillna(0)
for t in T:
    a=n[t];print(t,[int(((a>=lo)&(a<hi)).sum()) for lo,hi in [(1,20),(20,50),(50,100),(100,140),(140,160),(160,200),(200,500)]],'noinp active',int(((n.ind==0)&(a>0)).sum()),'noout active',int(((n.out==0)&(a>0)).sum()))
# stimulated candidates: rate 140-160 & low indeg
for t in T:
    m=(n[t]>=140)&(n[t]<=160);print(t,m.sum(),'ind median',n.ind[m].median(),'ind==0',(n.ind[m]==0).sum())
for t in ['trial_0_hz','trial_2_hz','trial_3_hz','trial_5_hz']:
    d=n[(n[t]>100)];print(t,len(d),'ind med',d.ind.median(),'out med',d.out.median(),'ind<=10',(d.ind<=10).sum())
