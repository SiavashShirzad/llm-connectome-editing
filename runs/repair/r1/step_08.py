import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
e['pt']=n.type.values[e.pre.values];e['qt']=n.type.values[e.post.values];e['qc']=n['class'].values[e.post.values]
o=e[(e.pt=='ORN_DM1')&(e.qc=='ALPN')]
print(o.groupby('qt').w.agg(['size','sum']).sort_values('sum',ascending=False).head(8))
o=e[(e.pt=='ORN_DM1')&(e.qc=='ALLN')]
print(o.groupby('qt').w.agg(['size','sum']).sort_values('sum',ascending=False).head(8))
# PN drive sources for a non-DM1 PN, e.g. DL2d_adPN
t=e[(e.qt=='DL2d_adPN')]
print(t.groupby(n['class'].values[t.pre.values]).w.agg(['size','sum']))
