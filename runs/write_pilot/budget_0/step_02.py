import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
a=kc.baseline_A_hz
for o in 'BCD':
    b=kc['baseline_%s_hz'%o]
    print(o,'A&o',((a>0)&(b>0)).sum(),'A only',((a>0)&(b==0)).sum())
other=(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1))
only=kc[(a>0)&(other==0)]
print(len(only),only.baseline_A_hz.describe().to_dict())
ids=set(only.index)
for t,tid in [('MBON01',[9,129643]),('MBON03',[129203,130335]),('MBON05',[459,129202]),('MBON06',[66,2512]),('MBON14',[246,1746,7217,8463])]:
    ee=e[e.post.isin(tid)&e.pre.isin(ids)]
    print(t,len(ee),ee.w.sum(),ee.w.mean())
