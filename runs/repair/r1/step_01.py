import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
e['ps']=n.sign.values[e.pre.values];e['nt']=n.consensus_nt.values[e.pre.values]
print(pd.crosstab(e.ps,np.sign(e.w)))
print(pd.crosstab(e.nt,np.sign(e.w)))
print(e.w.abs().describe())
