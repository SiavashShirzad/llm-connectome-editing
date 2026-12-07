import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');s=json.load(open('stimuli.json'))
print(e.w.describe().to_string())
print(e.w.abs().quantile([.5,.9,.99,.999,.9999]).to_string())
print(e.nlargest(8,'w').to_string()); print(e.nsmallest(5,'w').to_string())
pn=set(s['relay_neurons_idx'])
o=e[e.pre.isin(pn)]
print(len(o), o.w.describe().to_string())
print((o.w>0).mean(), (e.w>0).mean(), (e.w==0).mean())
print(o.groupby('pre').w.sum().describe().to_string())
print(o.post.value_counts().head(5).to_string())
print(s['odors'].keys() if isinstance(s['odors'],dict) else 0, {k:list(v.keys()) if isinstance(v,dict) else 0 for k,v in s['odors'].items()})
