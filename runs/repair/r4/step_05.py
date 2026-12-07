import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx').type
e['pt']=e.pre.map(t);e['qt']=e.post.map(t)
o=e[e.pt.str.startswith('ORN_',na=False)]
o=o.assign(post_sc=o.post.map(n.set_index('idx').superclass))
print(o.groupby('post_sc').w.agg(['count','sum','mean','max']))
g=o.groupby('qt').w.agg(['count','sum','mean','max']).sort_values('sum',ascending=False)
print(g.head(25))
# ORN->ORN?
print(o[o.qt.str.startswith('ORN',na=False)].shape)
