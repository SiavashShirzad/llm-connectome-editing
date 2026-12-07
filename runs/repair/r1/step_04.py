import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
e['pc']=n['class'].values[e.pre.values];e['qc']=n['class'].values[e.post.values]
e['nt']=n.consensus_nt.values[e.pre.values]
print(n[n['class']=='ALLN'].consensus_nt.value_counts())
a=e[(e.qc=='ALPN')]
print(a.groupby(['pc','nt']).w.agg(['size','sum']).sort_values('sum').iloc[[0,1,2,3,-3,-2,-1]])
l=e[(e.pc=='ALLN')]
print(l.groupby(['qc','nt']).w.agg(['size','sum','mean']).sort_values('size',ascending=False).head(8))
# ALLN->ALLN / ALPN->* ; mean |w| by class pair for olfactory
for c in ['ALLN','ALPN']:
  x=e[e.pc==c].groupby('qc').w.agg(['size','mean']).sort_values('size',ascending=False).head(6);print(c,x)
