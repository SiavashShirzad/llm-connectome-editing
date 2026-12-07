import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=n.set_index('idx')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']; ap=['MBON09','MBON11','MBON12','MBON13','MBON14']
for t in av+ap[-1:]:
    ids=n[n.type==t].idx.tolist()
    ee=e[e.post.isin(ids)]
    print(t,ids,len(ee),'pre classes',T.loc[ee.pre,'class'].value_counts().to_dict(),'wsum',ee.w.sum())
kc=n[n['class']=='Kenyon_Cell']
for o in 'ABCD': print(o,(kc['baseline_%s_hz'%o]>0).sum())
