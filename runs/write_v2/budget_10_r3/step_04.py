import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
m=n[n.type.isin(ap)];m=m[m.baseline_A_hz>0]
print(m[['type']+[f'baseline_{o}_hz' for o in 'ABCD']].to_string())
kc=n[n['class']=='Kenyon_Cell']
for p in m.index:
    s=e[(e.post==p)&e.pre.isin(kc.index)].copy()
    for o in 'ABCD': s[o]=kc.loc[s.pre,f'baseline_{o}_hz'].values
    x=s.w
    print(p,n.type[p],'wA-weighted',round((x*s.A).sum()),'B',round((x*s.B).sum()),'C',round((x*s.C).sum()),'D',round((x*s.D).sum()),
      'Aonly',round((x*s.A*((s.B+s.C+s.D)==0)).sum()))
