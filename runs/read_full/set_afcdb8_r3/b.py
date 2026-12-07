import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
post=set(e.post);pre=set(e.pre)
noin=np.array([i not in post for i in n.id])
print(noin.sum())
S=[]
for k in range(16):
    s=set(np.where(noin&(X[:,k]>50))[0]);S.append(s)
    print(k,len(s),end=' | ')
print()
import itertools
C=np.corrcoef(np.log1p(X.T))
np.set_printoptions(linewidth=200,precision=2)
print(C)
