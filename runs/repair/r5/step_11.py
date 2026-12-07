import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=['lLN1_a','lLN2T_a','lLN2T_c','lLN2T_e','lLN2X04','lLN2X05','lLN2X11','lLN2X12']
x=n[n.type.isin(T)].groupby('type')[['baseline_giant_fibre_hz','baseline_backward_walk_hz','baseline_odor_V_hz']].mean()
x['nout']=e[e.pre.isin(n.idx[n.type.isin(T)])].groupby(n.type.values[e.pre[e.pre.isin(n.idx[n.type.isin(T)])]]).size()
print(x)
