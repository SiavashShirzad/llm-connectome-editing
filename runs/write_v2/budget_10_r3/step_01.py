import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
for g in (ap,av):
    ids=n.index[n.type.isin(g)]
    s=e[e.post.isin(ids)]
    s=s.assign(pc=n.loc[s.pre,'class'].values)
    print(s.groupby(['post','pc']).w.agg(['count','sum']).to_string())
print(n[n.type.isin(av)][['type','baseline_A_hz']])
kc=n[n['class']=='Kenyon_Cell'];b=kc[[f'baseline_{o}_hz' for o in 'ABCD']]
print((b>0).sum().tolist(), ((b.baseline_A_hz>0)&(b.drop(columns='baseline_A_hz')==0).all(axis=1)).sum())
