import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
indeg=e.groupby('post').size();outdeg=e.groupby('pre').size()
n['ind']=n.id.map(indeg).fillna(0);n['out']=n.id.map(outdeg).fillna(0)
for t in ['trial_3_hz','trial_2_hz']:
    print(t);print(n.nlargest(14,t)[[t,'ind','out']].round(0).values.tolist())
    print('out==0 active',((n.out==0)&(n[t]>0)).sum(),'out>0 active',((n.out>0)&(n[t]>0)).sum())
