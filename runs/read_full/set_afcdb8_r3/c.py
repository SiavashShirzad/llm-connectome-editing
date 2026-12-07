import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
idx={v:i for i,v in enumerate(n.id)}
e['pi']=e.pre.map(idx);e['qi']=e.post.map(idx)
post=set(e.post);noin=np.array([i not in post for i in n.id])
od=np.bincount(e.pi,weights=np.abs(e.w),minlength=len(n))
for k in [0,2,4,6,10]:
    s=np.where(noin&(X[:,k]>50))[0]
    ee=e[e.pi.isin(s)]
    tg=ee.groupby('qi').w.sum()
    print(k,len(s),'meanrate',X[s,k].mean().round(0),'outsyn/neuron',od[s].mean().round(0),'ntargets',len(tg),'targets active',(X[tg.index,k]>1).mean().round(2),'top share',(np.sort(od[s])[-5:]/od[s].sum()).round(2))
# groups 1,11,12,14: top neurons
for k in [1,11,12,14]:
    t=np.argsort(-X[:,k])[:8]; print(k,np.round(X[t,k]),od[t].astype(int),[n.id[i] in post for i in t])
