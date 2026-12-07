import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ap=n[n.type.isin(['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'])]
rA=n.set_index('idx').baseline_A_hz; rD=n.set_index('idx').baseline_D_hz
for i,t,b in ap[['idx','type','baseline_A_hz']].values:
    s=e[e.post==i]; src=s.pre.map(n.set_index('class').index.__class__ and n.set_index('idx')['class'])
    drive=(s.w*s.pre.map(rA)).groupby(src).sum()
    print(i,t,b,{k:round(v) for k,v in drive.items()})
