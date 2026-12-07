import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
avi=n[n.type.isin(av)].idx
k=(kc[['baseline_%s_hz'%o for o in 'ABCD']]>0).astype(int)
a=kc[k.iloc[:,0]==1]; pat=k[k.iloc[:,0]==1].astype(str).agg(''.join,axis=1)
for p,g in a.groupby(pat): print(p,len(g),len(e[e.pre.isin(g.idx)&e.post.isin(avi)]), g.baseline_A_hz.mean())
