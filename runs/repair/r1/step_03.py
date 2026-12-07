import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
e['pt']=n.type.values[e.pre.values];e['qt']=n.type.values[e.post.values]
e['pc']=n['class'].values[e.pre.values];e['qc']=n['class'].values[e.post.values]
o=e[e.pt.isin(['ORN_DM1','ORN_DA1'])]
print(o.groupby(['pt','qc']).w.agg(['size','sum','mean']).sort_values('sum').to_string()[:2500])
print(n[n.type=='ORN_DM1'].shape, n['class'].value_counts().head(12))
