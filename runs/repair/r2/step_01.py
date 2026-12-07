import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
print(e.w.describe())
e['nt']=n.consensus_nt.values[e.pre.values]; e['sg']=np.sign(e.w)
print(pd.crosstab(e.nt,e.sg))
e['pc']=n['class'].values[e.pre.values]
e['postsc']=n.superclass.values[e.post.values]
print(e.groupby('nt').w.agg(['mean','min','max']))
# gaba weight stats
g=e[e.nt=='gaba'].w; print(g.describe())
# ORN/PN/LN types
t=n.type.fillna('')
print(t[t.str.contains('lPN|adPN|PN')].str.replace(r'^[A-Z0-9]+_','',regex=True).value_counts().head(8))
print(n[t.str.startswith('ORN')].superclass.value_counts().head(3))
