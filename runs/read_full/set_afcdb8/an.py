import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
print(n.shape,e.shape)
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
print((X>0).sum(0)); print(X.mean(0).round(2)); print(X.max(0).round(0))
# drivers: neurons with high rate in trial and no inputs
indeg=e.groupby('post').size()
n['indeg']=n.id.map(indeg).fillna(0)
src=n[n.indeg==0]
print(len(src))
S=src[T].values
for k in range(16):
    a=src[src[T[k]]>=100]
    print(k,len(a),(src[T[k]]>0).sum())
C=np.corrcoef(np.log1p(X.T));np.set_printoptions(linewidth=250)
print(C.round(2))
