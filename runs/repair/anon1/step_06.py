import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');n=pd.read_feather('neurons.feather').set_index('idx')
s=json.load(open('stimuli.json'));pns=set(s['relay_neurons_idx'])
od=['baseline_odor_DM1_hz','baseline_odor_DA1_hz','baseline_odor_V_hz','baseline_odor_DL5_hz']
m=n[od].mean(axis=1)
i=e[e.post.isin(pns)].copy();i['rate']=m.reindex(i.pre).values;i['drive']=i.w*i.rate
print('PN mean rate',m.loc[list(pns)].describe()[['mean','50%','max']].values)
# presyn category: PN presyn
i['prePN']=i.pre.isin(pns)
print(i.groupby('prePN').drive.sum().to_dict(), i.groupby('prePN').w.agg(['sum','count']).to_dict())
g=i.groupby('pre').agg(w=('w','sum'),d=('drive','sum'),c=('w','size'),r=('rate','first'))
print(g.sort_values('d',ascending=False).head(12).to_string())
print(g.sort_values('d').head(5).to_string())
# PN->PN
pp=i[i.prePN];print('PN->PN',len(pp),pp.w.describe()[['mean','max','min']].values,(pp.w>0).mean())
