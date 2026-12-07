import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
R=kc[[f'baseline_{o}_hz' for o in 'ABCD']];R.columns=list('ABCD')
m18=n[n.type=='MBON18'].idx
x=e[e.pre.isin(kc.index)&e.post.isin(m18)].groupby('pre').w.sum()
c=R.loc[x.index].mul(x,axis=0)
print(c.sum())
o=R.loc[x.index][['B','C','D']].max(axis=1)
sel=(R.loc[x.index].A>=2*o+1)
print(sel.sum(), c[sel].sum().tolist())
sel2=(R.loc[x.index].A>=1.5*o)&(R.loc[x.index].A>=3)
print(sel2.sum(), c[sel2].sum().tolist())
