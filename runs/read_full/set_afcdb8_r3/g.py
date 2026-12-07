import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
idx={v:i for i,v in enumerate(n.id)}
e['pi']=e.pre.map(idx);e['qi']=e.post.map(idx)
post=set(e.post);noin=np.array([i not in post for i in n.id])
G={'g74':0,'g270':2,'g55':4,'g204':6,'g131':10}
S={};Tg={}
for nm,k in G.items():
    s=np.where(noin&(X[:,k]>50))[0];S[nm]=s
    ee=e[e.pi.isin(s)];Tg[nm]=set(ee.qi)
    print(nm,len(s),'pos frac',(ee.w>0).mean().round(2),'nsyn',ee.w.abs().sum(),'indeg-of-targets mean',e[e.qi.isin(Tg[nm])].groupby('qi').w.apply(lambda x:x.abs().sum()).mean().round(0),'recip? tgt out to stim',e[e.qi.isin(Tg[nm])&e.pi.isin(s)].shape[0])
ks=list(G)
for a in ks:print(a,[round(len(Tg[a]&Tg[b])/len(Tg[a]),2) for b in ks])
# does s group have non-sensory? presynaptic to others in noin (sensory-sensory?)
# rate of targets: strongest targets
for nm,k in G.items():
    tg=np.array(sorted(Tg[nm]));print(nm,'targets rate mean',X[tg,k].mean().round(1),'max',X[tg,k].max().round(0))
