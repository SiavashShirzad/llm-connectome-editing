import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
idx={v:i for i,v in enumerate(n.id)}
od=np.bincount(e.pre.map(idx),minlength=len(n))
for k in [1,11,12,14]:
    s=np.where(X[:,k]>120)[0]; print(k,len(s),sorted(s)[:12],od[s][:12])
    # active count, top outdeg neuron rates
big=np.where(od>4000)[0];print(big,od[big]);print(np.round(X[big][:, [1,11,12,14]]))
for k in [1,11,12,14]:
    print(k,(X[:,k]>0).sum(),X[:,k].mean())
