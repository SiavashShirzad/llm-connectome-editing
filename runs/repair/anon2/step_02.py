import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
e=pd.read_feather('edges.feather')
s=json.load(open('stimuli.json'))
print({k:(list(v.keys()) if isinstance(v,dict) else 0) for k,v in s.items() if isinstance(v,dict)})
od=n.iloc[:,:4]; hi=(od>150).any(axis=1); print(hi.sum())
act=(od>0).any(axis=1)
# in/out degree stats
outw=e.groupby('pre').w.agg(['sum','count','min','max']); inw=e.groupby('post').w.agg(['sum','count','min','max'])
print(outw.describe().loc[['mean','50%','max']]); 
# outliers in weight
for q in [.9999,.99999]: print(q,e.w.quantile(q),e.w.quantile(1-q))
big=e[e.w.abs()>300]; print(len(big)); print(big.sort_values('w').head(5)); 
# per-post-neuron net input vs rate
ex=e[e.w>0].groupby('post').w.sum().rename('ex'); inh=(-e[e.w<0].groupby('post').w.sum()).rename('inh')
d=pd.concat([ex,inh],axis=1).fillna(0).reindex(n.index).fillna(0); d['r']=od.mean(axis=1)
d['ratio']=d.inh/(d.ex+1)
print(d.groupby(pd.qcut(d.ratio.rank(method='first'),10)).r.mean())
print(d[hi].describe().loc[['mean','50%']]); print(d[~hi].describe().loc[['mean','50%']])
