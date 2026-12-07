import pandas as pd, numpy as np
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
r=np.load("r10.npy"); t=n.set_index('idx')
isPN=(n.type.str.contains('PN$',na=False)&n.type.str.contains('_')).values
pn=n[isPN]
print(pn.type.str.split('_').str[0].nunique())
# non-own PNs under DM1 (col0)
oth=pn[~pn.type.str.startswith('DM1_')]
print(np.percentile(r[oth.idx,0],[10,50,90,99]))
# control change: which neurons changed most in giant fibre
b=n.baseline_giant_fibre_hz.values; print(np.corrcoef(b,r[:,4])[0,1])
dd=np.abs(b-r[:,4]); top=np.argsort(-dd)[:10]; print(n.type.values[top], b[top], r[top,4])
# drive of oth PNs by source type
i=e[e.post.isin(oth.idx)].copy(); i['c']=i.w*r[i.pre.values,0]; i['pt']=i.pre.map(t.type)
g=i.groupby('pt').c.sum().sort_values(); print(g.head(5).to_dict()); print(g.tail(10).to_dict())
