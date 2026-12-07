import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
print(n.shape,e.shape,list(n.columns),list(e.columns))
T=[c for c in n.columns if c.startswith('trial')];print(T)
X=n[T].values
print((X>0).sum(0), X.sum(0).round(0))
print(np.round(np.corrcoef(X.T),2))
# driven neurons: very high rate
for i,c in enumerate(T):
    print(c,(X[:,i]>=100).sum(),(X[:,i]>=50).sum(), np.sort(X[:,i])[-3:])
