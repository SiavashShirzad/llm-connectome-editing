import pandas as pd, json
n=pd.read_feather('neurons.feather');print(n.head(3),n.columns.tolist())
s=json.load(open('stimuli.json'));print({k:(type(v).__name__,len(v)) for k,v in s.items()})
print(str(s)[:600])
