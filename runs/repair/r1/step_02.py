import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
n['r']=n.baseline_odor_DM1_hz
print(n[n.r>150].groupby(['superclass','type']).size().sort_values(ascending=False).head(15))
e['pt']=n.type.values[e.pre.values];e['qt']=n.type.values[e.post.values]
e['a']=e.w.abs()
g=e.groupby('pt').a.agg(['mean','max','size']).sort_values('mean',ascending=False);print(g.head(12))
print(e.a.quantile([.99,.999,.9999]).values)
print(e[e.a>500].groupby(['pt','qt']).size().sort_values(ascending=False).head(10))
