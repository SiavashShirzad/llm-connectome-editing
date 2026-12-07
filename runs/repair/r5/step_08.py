import pandas as pd
n=pd.read_feather('neurons.feather')
x=n[n.type.fillna('').str.contains('LN')&n.type.fillna('').str.startswith(('lLN','il3LN','LN','vLN','mLN'))]
g=x.groupby('type').agg(n=('idx','size'),sign=('sign','mean'),hz=('baseline_odor_DM1_hz','mean'))
print(g.to_string())
