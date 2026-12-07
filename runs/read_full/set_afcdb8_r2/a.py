import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
print(n.shape,e.shape)
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
print((X>0).sum(0));print(X.sum(0).round(0))
c=np.corrcoef(X.T);np.set_printoptions(linewidth=200,precision=2);print(c)
