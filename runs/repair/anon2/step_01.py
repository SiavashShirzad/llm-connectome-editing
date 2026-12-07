import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather'); print(n.shape, list(n.columns))
e=pd.read_feather('edges.feather'); print(e.shape, e.dtypes.to_dict())
s=json.load(open('stimuli.json')); print({k:(type(v).__name__,len(v)) for k,v in s.items()})
print(e.w.describe())
print((e.w>0).mean(),(e.w<0).mean(),(e.w==0).mean())
