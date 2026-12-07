import pandas as pd,numpy as np,scipy.sparse as sp
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
idx=pd.Series(np.arange(len(n)),index=n.id)
W=sp.csr_matrix((e.w.values.astype(float),(idx[e.pre].values,idx[e.post].values)),shape=(len(n),)*2)
indeg=np.asarray((W!=0).sum(0)).ravel()
for k in range(8):
    r=n[f'trial_{k}_hz'].values
    inp=W.T@r
    m=r>100
    # driven: rate high but input weak
    drv=(r>100)&(inp<=np.percentile(inp[m],20)) 
    # fit
    a=r[(indeg>0)];
    print(k,'r>100',m.sum(),'low-input high-rate',(r>100)&(inp<20),'' ,int(((r>100)&(inp<20)).sum()),int(((r>100)&(inp<5)).sum()))
