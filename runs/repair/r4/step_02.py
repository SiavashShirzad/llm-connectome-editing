import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
print(n.sign.value_counts().to_dict(), n.consensus_nt.value_counts().head(8).to_dict())
t=n.set_index('idx').type
e['pt']=e.pre.map(t);e['qt']=e.post.map(t)
print(e.reindex(e.w.abs().sort_values(ascending=False).index).head(15)[['pre','post','w','pt','qt']])
# sign mismatch
s=n.set_index('idx').sign
e['ps']=e.pre.map(s)
print(pd.crosstab(e.ps,e.w>0))
orn=e[e.pt.str.startswith('ORN',na=False)]
print(len(orn),orn.qt.value_counts().head(10).to_dict())
