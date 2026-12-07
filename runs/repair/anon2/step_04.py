import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
e=pd.read_feather('edges.feather')
od=n.iloc[:,:4].mean(axis=1)
e['a']=e.w.abs()
g=e.groupby('pre').agg(m=('a','mean'),c=('a','size'),s=('w',lambda x:(x>0).mean()))
g['r']=od.reindex(g.index).values
g['sign']=np.where(g.s>0.5,'E','I')
print(g.groupby('sign').agg(n=('m','size'),m=('m','mean'),r=('r','mean'),act=('r',lambda x:(x>0).mean())))
t=g.sort_values('m',ascending=False).head(15); print(t)
print(g[g.r>150].groupby('sign').size(), g[g.r>150].m.describe())
# active neuron set: where do hot neurons' inputs come from
hot=set(od.index[od>150]); h=e[e.post.isin(hot)]
src=h.groupby('pre').w.sum(); print(src.sort_values().head(3).values, src.sort_values().tail(8))
print(len(hot), h.pre.isin(hot).mean(), (h.w>0)[h.pre.isin(hot)].mean())
