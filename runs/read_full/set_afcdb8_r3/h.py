import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
idx={v:i for i,v in enumerate(n.id)}
od=np.bincount(e.pre.map(idx),minlength=len(n));ind=np.bincount(e.post.map(idx),minlength=len(n))
oth=np.delete(X,[11],axis=1).max(1)
s=np.where((X[:,11]>100)&(oth<20))[0];print(len(s),X[s,11].round(),od[s],ind[s])
for k in [1,12,14]:
    oth=np.delete(X,[1,12,14],axis=1).max(1)
    s=np.where((X[:,k]>100)&(oth<20))[0];print(k,len(s),np.round(X[s,k].mean()),od[s].mean(),ind[s].mean())
