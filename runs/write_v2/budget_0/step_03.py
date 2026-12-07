import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
A=n.index[n.type.isin(av)];P=n.index[n.type.isin(ap)]
s=e[e.pre.isin(A)&e.post.isin(P)];print(len(s),s.w.sum());print(s.assign(pt=n.loc[s.post,'type'].values).groupby('pt').w.agg(['count','sum']))
s=e[e.pre.isin(P)&e.post.isin(A)];print(len(s),s.w.sum())
print(n.loc[P,['type','baseline_A_hz','baseline_B_hz']].sort_values('type').to_string())
