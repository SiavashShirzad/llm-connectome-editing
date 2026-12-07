import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
a=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1)==0)]
d=pd.read_feather('d07.feather')
s=e[e.pre.isin(a.index)&e.post.map(n.type).isin(['MBON03','MBON04'])].copy(); s['w']*=10
print(len(s))
d=pd.concat([d,s[['pre','post','w']]]); d.to_feather('d08.feather')
summ,r=harness.forward(d); print(summ)
r['type']=n.type; m=r[r.type.str.startswith('MBON')&(r.A>5)]; print(m.sort_values('A').to_string())
