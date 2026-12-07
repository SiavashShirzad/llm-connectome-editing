import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
for m in (125397,3911):
    s=e[e.post==m];s=s.assign(c=n.loc[s.pre,'class'].values,t=n.loc[s.pre,'type'].values)
    print(m,s.groupby('c').w.agg(['count','sum']).to_dict('index'))
    print(s[s.c!='Kenyon_Cell'].sort_values('w').head(8)[['pre','t','w']].to_string())
    k=s[s.c=='Kenyon_Cell'];r=n.loc[k.pre]
    for o in 'ABCD': print(o,'KC w active',k.w.values[(r['baseline_%s_hz'%o]>0).values].sum())
    a=((r.baseline_A_hz>0)&(r[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]==0).all(axis=1)).values
    print('Aonly w',k.w.values[a].sum(),a.sum())
