import pandas as pd,numpy as np,scipy.sparse as sp
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
idx=pd.Series(np.arange(len(n)),index=n.id)
W=sp.csr_matrix((e.w.values.astype(float),(idx[e.pre].values,idx[e.post].values)),shape=(len(n),)*2)
ind=np.asarray((W!=0).sum(0)).ravel();out=np.asarray((W!=0).sum(1)).ravel()
Win=np.abs(W)
def sets():
    r={k:n[f'trial_{k}_hz'].values for k in range(8)}
    inp={k:W.T@r[k] for k in r}
    return r,inp
r,inp=sets()
S={0:np.where((r[0]>100)&(inp[0]<20))[0],1:np.where((r[1]>100)&(inp[1]<20))[0],5:np.where((r[5]>100)&(inp[5]<20))[0],3:np.where((r[3]>100)&(inp[3]<20))[0]}
for k,s in S.items():
    B=(W[s]!=0).astype(float)
    tot=np.asarray(B.sum(1)).ravel()
    inter=(B@B.T).toarray();
    d=np.diag(inter);un=d[:,None]+d[None,:]-inter;J=inter/np.maximum(un,1)
    print(k,len(s),'ind mean',ind[s].mean().round(1),'out mean',out[s].mean().round(1),'meanJaccard',J[np.triu_indices(len(s),1)].mean().round(3),'wout',np.asarray(Win[s].sum(1)).mean().round(1))
# overlap of S sets
print({(a,b):len(set(S[a])&set(S[b])) for a in S for b in S if a<b})
# inputs of S0 neurons: from whom
s=S[0];print('S0 in-synapses',np.asarray(Win[:,s].sum(0)).ravel()[:10], 'S0 inputs from S0',Win[s][:,s].sum()/Win[:,s].sum())
