import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');t=ts.values
R=np.load('r05.npy');r=R[:,0]
print(pd.Series(t[r>0]).value_counts().head(5).to_dict())
tg=np.where(ts.str.startswith('DA1_lPN').values)[0]; print(r[tg])
m=np.isin(e.post.values,tg)
d=e[m].copy(); d['pt']=t[d.pre]; d['c']=d.w*r[d.pre]
g=d.groupby('pt').agg(n=('w','size'),w=('w','sum'),c=('c','sum')).sort_values('c',ascending=False)
print(g.head(8)); print(g.tail(4))
# class of active
print(n.assign(r=r)[r>20].superclass.value_counts().head(8))
# ORN_DM1 rates and who else is active among ORN
print(r[(ts=='ORN_DM1').values].mean(), r[(ts=='ORN_DA1').values].mean())
