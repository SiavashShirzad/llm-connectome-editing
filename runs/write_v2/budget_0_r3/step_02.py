import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
AP=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];AV=['MBON01','MBON03','MBON04','MBON05','MBON06']
for t in AP+AV: 
    s=n[n.type==t]; print(t,len(s),s.baseline_A_hz.sum(),s.baseline_B_hz.sum(),s.baseline_C_hz.sum(),s.baseline_D_hz.sum())
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
other=(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1))
Aonly=kc[(kc.baseline_A_hz>0)&(other==0)]
print('Aonly',len(Aonly),Aonly.baseline_A_hz.describe().round(1).to_dict())
av=n[n.type.isin(AV)].set_index('idx')
ee=e[e.pre.isin(Aonly.index)&e.post.isin(av.index)].copy()
ee['t']=ee.post.map(av.type)
print(ee.groupby('t').w.agg(['count','sum']))
m18=n[n.type=='MBON18'].idx
print(e[e.pre.isin(Aonly.index)&e.post.isin(m18)].w.agg(['count','sum']))
print(n[n.type=='MBON18'][['idx','baseline_A_hz','baseline_B_hz','baseline_C_hz','baseline_D_hz']])
