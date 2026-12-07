import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
a=kc.baseline_A_hz
other=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
only=set(kc[(a>0)&(other==0)].index)
def drive(tid,sel=None):
    ee=e[e.post.isin(tid)&e.pre.isin(kc.index)]
    s=(ee.w*ee.pre.map(a)).groupby(ee.post).sum()
    s2=(ee.w*ee.pre.map(a)*ee.pre.isin(only)).groupby(ee.post).sum()
    return s.round().to_dict(),s2.round().to_dict()
for t,tid in [('MBON14',[246,1746,7217,8463]),('MBON01',[9,129643]),('MBON05',[459,129202]),('MBON06',[66,2512]),('MBON03',[129203,130335])]:
    print(t,drive(tid))
