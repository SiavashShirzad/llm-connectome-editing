import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
R=kc[['baseline_%s_hz'%o for o in 'ABCD']]
oth=R.iloc[:,1:].max(axis=1)
spec=kc.index[(R.iloc[:,0]>=3)&(oth==0)]
print(len(spec), R.loc[spec].iloc[:,0].describe()[['mean','max']].values)
av=n.index[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])]
m18=n.index[n.type=='MBON18']
for name,tg in [('av',av),('m18',m18)]:
    s=e[e.pre.isin(spec)&e.post.isin(tg)]
    print(name,len(s),s.pre.nunique(),s.w.sum(),s.groupby('post').w.agg(['count','sum']).to_dict())
# input to each av MBON from all KCs
s=e[e.pre.isin(kc.index)&e.post.isin(av)]
print(s.groupby('post').w.agg(['count','sum']))
# MBON18 input from KCs active in A
s=e[e.pre.isin(kc.index)&e.post.isin(m18)];print(s.groupby('post').w.agg(['count','sum']))
