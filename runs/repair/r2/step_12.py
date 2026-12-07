import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');t=ts.values
R=np.load('r11.npy');r=R[:,0]
d5=pd.read_feather('d11.feather')
key=lambda a:a.pre.values.astype(np.int64)*200000+a.post.values
e=e[~np.isin(key(e),key(d5))]
tg=np.where(ts.str.startswith('DA1_lPN').values)[0]
m=np.isin(e.post.values,tg)
d=e[m].copy(); d['pt']=t[d.pre]; d['c']=d.w*r[d.pre]
d=d[~d.pt.str.startswith("ORN")]
g=d.groupby('pt').agg(n=('w','size'),w=('w','sum'),c=('c','sum')).sort_values('c',ascending=False)
print(g.head(8)); print(g.tail(4))
print('PN rate',R[tg,0])
dd=e[np.isin(e.post.values,tg)&(e.w.values>0)].copy();dd['pt']=t[dd.pre]
print(dd.groupby('pt').w.sum().sort_values().tail(5))
