import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx');m=n[n['class']=='MBON'].set_index('idx')
act=(kc[[f'baseline_{o}_hz' for o in 'ABCD']]>0)
spec=kc[act.baseline_A_hz & ~act.baseline_B_hz & ~act.baseline_C_hz & ~act.baseline_D_hz].index
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
s=e[e.pre.isin(spec)&e.post.isin(m.index)&(e.post.map(m.type).isin(av))].copy()
s['w']=s.w*10
d=s[['pre','post','w']].reset_index(drop=True)
d.to_feather('/tmp/d2.feather') if False else None
summ,r=harness.forward(d)
print(len(d));print(summ.to_string())
