import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
b=kc[[f'baseline_{o}_hz' for o in 'ABCD']]
spec=b[(b.baseline_A_hz>=2)&(b.baseline_B_hz==0)&(b.baseline_C_hz==0)&(b.baseline_D_hz==0)]
ids=n[n.type.isin(av)].idx
ea=e[e.pre.isin(spec.index)&e.post.isin(ids)]
best=ea.loc[ea.groupby('pre').w.idxmax()].copy()
best['sc']=best.w*spec.loc[best.pre].baseline_A_hz.values
best=best.sort_values('sc',ascending=False).head(70)
best['w']=best.w*10
delta=best[['pre','post','w']].reset_index(drop=True)
delta.to_feather('d04.feather')
s,r=harness.forward(delta); print(len(delta)); print(s.round(2).to_string())
