import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
print(n.shape,e.shape)
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
print(np.round(X.mean(0),2));print((X>0).sum(0))
# top-firing neurons: likely stimulated (no inputs)
indeg=set(e.post)
for k in range(16):
    x=X[:,k];top=np.argsort(-x)[:300]
    noin=[i for i in top if n.id[i] not in indeg]
    print(k,len(noin),np.round(x[top[:3]],0))
