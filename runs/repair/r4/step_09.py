import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')
c='baseline_odor_DM1_hz'
pn=n[n.type.str.contains('PN$',na=False)&n.type.str.contains('_')&~n.type.str.startswith('DM1_')]
print(pn[c].describe()[['mean','50%','max']].to_dict(), (pn[c]>20).mean())
i=e[e.post.isin(pn.idx)].copy()
i['r']=i.pre.map(t[c]);i['c']=i.w*i.r
i['pt']=i.pre.map(t.type)
g=i.groupby('pt').agg(c=('c','sum'),k=('w','size')).sort_values('c')
print(g.head(6)); print(g.tail(12))
print(i[i.r>0].groupby(i.w>0).c.sum())
