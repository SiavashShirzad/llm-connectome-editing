import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
n['R']=n[['baseline_odor_DM1_hz','baseline_odor_DA1_hz','baseline_odor_V_hz','baseline_odor_DL5_hz']].mean(axis=1)
for c in ['ALLN','ALPN']:
  m=n[n['class']==c]; print(c, m.groupby('consensus_nt').R.agg(['size','mean']).to_dict('index'))
  print(m.type.value_counts().head(8).to_dict())
ex=n[(n['class']=='ALLN')&(n.consensus_nt=='acetylcholine')]
print(ex.groupby('type').R.agg(['size','mean']).sort_values('mean',ascending=False).head(10))
