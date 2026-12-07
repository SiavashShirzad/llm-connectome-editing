import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
idx={v:i for i,v in enumerate(n.id)}
od=np.bincount(e.pre.map(idx),minlength=len(n));ind=np.bincount(e.post.map(idx),minlength=len(n))
for k in [1,11,12,14]:
    t=np.argsort(-X[:,k])[:6];print(k,t,np.round(X[t,k]),od[t],ind[t])
# neurons strongly differing between 11 and 1
d=X[:,11]-X[:,1];t=np.argsort(-np.abs(d))[:8];print(t,np.round(X[t][:,[1,11,12,14]]),od[t])
print(np.round(X[[2797,7016,8869]][:,[1,11,12,14]]))
