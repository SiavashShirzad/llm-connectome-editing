import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[c for c in n.columns if c.startswith('trial')]
indeg=e.groupby('post').size();outdeg=e.groupby('pre').size()
n['ind']=n.id.map(indeg).fillna(0);n['out']=n.id.map(outdeg).fillna(0)
print('noinput',(n.ind==0).sum())
s=n[n.ind==0]
for t in T:
    a=s[t]; print(t,(a>50).sum(),round(a[a>50].median(),0),round(a[a>50].sum()), 'mean all noinp',round(a.mean(),2))
# stimulated sets
S={t:set(s.id[s[t]>100]) for t in T}
for t in T: print(t,len(S[t]),[len(S[t]&S[u]) for u in T])
# downstream non-sensory top
for t in T:
    d=n[n.ind>0].nlargest(3,t)[[t,'ind','out']].values.round(0).tolist();print(t,d)
