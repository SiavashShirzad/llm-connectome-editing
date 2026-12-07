import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('?').values
# non-PN odor-active neurons: connectivity into lLN1_bc & lLN2 types; list per-type mean weight of edges
e['pt']=t[e.pre.values];e['qt']=t[e.post.values]
g=e.groupby(['pt','qt']).w.agg(['mean','size','sum'])
g=g[g['size']>=10]
print(g.sort_values('mean',key=abs).tail(25))
# ORN->PN own vs other channel weights
