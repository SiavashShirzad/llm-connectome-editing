import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=[f'trial_{k}_hz' for k in range(16)]
X=n[T].values
idx={v:i for i,v in enumerate(n.id)}
e['pi']=e.pre.map(idx);e['qi']=e.post.map(idx)
ind=np.bincount(e.qi,minlength=len(n))
A=set(np.where(X[:,1]>100)[0]);B=set(np.where(X[:,11]>100)[0]);C=set(np.where(X[:,14]>100)[0])
print(len(A),len(B),len(A&B),len(A&C))
# neurons high in 11 but low in 1, and vice versa
b=[i for i in B if X[i,1]<20];a=[i for i in A if X[i,11]<20]
print(len(b),len(a))
# mean in-degree from high set
print('11 only',[ (int(i),round(X[i,11]),ind[i]) for i in b][:10])
print('1 only',[ (int(i),round(X[i,1]),ind[i]) for i in a][:12])
# rate of neurons 1-only set in all trials
print(np.round(X[a][:, :].mean(0),0))
