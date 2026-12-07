import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=n.set_index('idx')
a=T.baseline_A_hz
for t,tid in [('MBON14',[246,1746]),('MBON01',[9,129643]),('MBON05',[459,129202]),('MBON06',[66,2512]),('MBON04',[131995,133734])]:
    ee=e[e.post.isin(tid)].copy()
    ee['c']=T.loc[ee.pre,'class'].values; ee['t']=T.loc[ee.pre,'type'].values
    ee['d']=ee.w*ee.pre.map(a)
    print(t, ee.groupby('c').d.sum().round().to_dict())
    print('  neg:',ee[ee.w<0].groupby('t').d.sum().round().sort_values().head(4).to_dict(), 'neg KC w',ee[(ee.w<0)&(ee.c=='Kenyon_Cell')].shape[0])
