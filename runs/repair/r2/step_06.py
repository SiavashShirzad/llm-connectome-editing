import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');t=ts.values
r=n.baseline_odor_DM1_hz.values
tg=np.where(ts.str.startswith('DA1_lPN').values)[0]
print(len(tg), r[tg][:10])
m=np.isin(e.post.values,tg)
d=e[m].copy(); d['pt']=t[d.pre]; d['c']=d.w*r[d.pre]
g=d.groupby('pt').agg(n=('w','size'),w=('w','sum'),c=('c','sum')).sort_values('c',ascending=False)
print(g.head(12)); print(g.tail(6))
