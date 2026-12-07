import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather')
g=e.assign(p=e.w>0).groupby('pre').p.agg(['mean','count'])
print(pd.cut(g['mean'],[-.01,0,.05,.2,.5,.8,.95,.999,1]).value_counts().sort_index())
# weight magnitude distribution per sign
for sg,m in [('+',e.w>0),('-',e.w<0)]:
    a=e.w[m].abs(); print(sg,a.quantile([.1,.5,.9,.99,.999]).values)
# mean abs weight per presyn neuron: outliers
a=e.assign(a=e.w.abs()).groupby('pre').a.mean(); print(a.describe())
print(a.quantile([.5,.9,.99,.999]).values)
