import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
ap=[655,1304,1657,3469,3505,3911,15063,18711,20970,23133,25548,28030,33097,42307,125397,129201,129664,129766,130104,142126]
Ao=[30,120,296,390,484,486]
t=e[e.pre.isin(Ao)]
print(len(t),t.w.describe()[['min','50%','max']].tolist())
tg=t.groupby('post').w.sum()
d=n.loc[tg.index]
print(len(tg))
# A-specific: active in A, silent in others
sp=d[(d.baseline_A_hz>0)&(d[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)==0)]
print('A-specific targets',len(sp)); 
# their onward edges
o=e[e.pre.isin(sp.index)]
print('to avoid',o[o.post.isin(av)].shape,'to approach',o[o.post.isin(ap)].shape)
print(o[o.post.isin(av)].groupby('post').w.agg(['count','sum']))
print(o[o.post.isin(ap)].groupby('post').w.agg(['count','sum']))
# first-step targets of sp that are in avoid-set-presyn
pa=e[e.post.isin(av)&e.pre.isin(sp.index)];print(pa.shape)
# rate of sp
print(sp.baseline_A_hz.describe()[['min','50%','max']].tolist())
# all A-specific active neurons
a=n[(n.baseline_A_hz>0)&(n[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)==0)]
print('A-specific active total',len(a))
oo=e[e.pre.isin(a.index)]
print(oo[oo.post.isin(av)].groupby('post').w.agg(['count','sum']))
print(oo[oo.post.isin(ap)].groupby('post').w.agg(['count','sum']))
