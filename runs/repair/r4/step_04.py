import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
l=n[n.type.str.contains('LN',na=False)&(n.superclass=='ol_intrinsic')|n.type.str.startswith('lLN',na=False)]
print(len(l)); print(pd.crosstab(l.type.str.extract(r'^([A-Za-z]*LN)')[0],l.consensus_nt).head(15))
l=n[n.type.str.startswith('lLN',na=False)]
print(l.groupby('type').agg(n=('idx','size'),s=('sign','mean'),r=('baseline_odor_DM1_hz','mean')).head(30))
