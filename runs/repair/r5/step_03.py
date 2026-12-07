import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather')
c='baseline_odor_DM1_hz'
h=n[n[c]>150]
print(h.superclass.value_counts().head(8));print(h.type.value_counts().head(15));print(h.consensus_nt.value_counts())
a=n[n[c]>0];print(a.superclass.value_counts().head(8))
print(n[n[c]>0].groupby('type')[c].agg(['mean','count']).sort_values('count').tail(15))
