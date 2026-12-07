import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
for k in [1,11,12,14]:
    print(k,[(X[:,k]>t).sum() for t in (50,100,140,150,200)])
a=X[:,[1,12,14]]
print(np.corrcoef(a.T).round(2))
s=np.where(X[:,1]>100)[0];print(np.round(np.percentile(X[s][:,[1,12,14,11]],[10,50,90],axis=0)))
