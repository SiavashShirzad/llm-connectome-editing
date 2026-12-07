import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('')
for p in ['lLN1_bc','lLN2T_a','lLN2T_c','lLN2T_e','lLN2X04']:
    s=n[ts==p]; print(p,len(s),s.consensus_nt.value_counts().to_dict(), s.sign.value_counts().to_dict())
d=pd.read_feather('d05.feather'); print(len(d), ts[d.pre.values].value_counts().head(12).to_dict())
