import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
s=e[e.post.isin([3911,125397])&e.pre.isin(kc.index)&(e.w>0)]
g=s.groupby('pre').w.sum()
t=pd.DataFrame({o:kc.loc[g.index,f'baseline_{o}_hz'] for o in 'ABCD'});t['w']=g
t['sc']=t.A-t[['B','C','D']].mean(axis=1)
tot={o:(t[o]*t.w).sum() for o in 'ABCD'}
print({k:round(v) for k,v in tot.items()}, (t.A>0).sum())
t=t[t.A>0].sort_values('sc',ascending=False)
for N in (20,40,60,80,120):
    x=t.iloc[:N]; print(N,{o:round((x[o]*x.w).sum()/tot[o],2) for o in 'ABCD'},'edges',s.pre.isin(x.index).sum())
