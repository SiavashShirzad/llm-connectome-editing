import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx');m=n[n['class']=='MBON'].set_index('idx')
b=kc[[f'baseline_{o}_hz' for o in 'ABCD']]
a=b.baseline_A_hz>0
print('A active, #other odors active:',(b[a]>0).sum(axis=1).value_counts().to_dict())
spec=b[a&((b[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]>0).sum(axis=1)==0)].index
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
s=e[e.pre.isin(spec)&e.post.isin(m.index)&e.post.map(m.type).isin(ap)]
print(len(s),s.w.sum(), s.groupby(s.post.map(m.type)).w.agg(['count','sum']).to_dict())
print(b.loc[spec].baseline_A_hz.sum(), b[a].baseline_A_hz.sum())
