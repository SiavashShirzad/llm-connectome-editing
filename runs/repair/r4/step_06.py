import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
c='baseline_odor_DM1_hz'
a=n[n[c]>150]
print(a.superclass.value_counts().to_dict())
print(a.type.value_counts().head(15).to_dict())
print(a.sign.value_counts().to_dict())
m=n[(n[c]>0)]
print(len(m), m.superclass.value_counts().head(5).to_dict())
# edges into active set from active set
t=n.set_index('idx')
hi=set(a.idx)
ee=e[e.post.isin(hi)]
print('in-edges to hi',len(ee),'from hi',ee.pre.isin(hi).mean(), 'w sum from hi', ee[ee.pre.isin(hi)].w.sum())
x=ee.assign(pt=ee.pre.map(t.type)).groupby('pt').w.sum().sort_values()
print(x.head(5).to_dict(),x.tail(8).to_dict())
