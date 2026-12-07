import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('?').values
e['pt']=t[e.pre.values];e['qt']=t[e.post.values]
top=e.reindex(e.w.abs().sort_values(ascending=False).index).head(25)
print(top[['pre','post','w','pt','qt']].to_string())
print((e.w.abs()>300).sum(),(e.w.abs()>500).sum())
