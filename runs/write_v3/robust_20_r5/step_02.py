import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx');m=n[n['class']=='MBON'].set_index('idx')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
sel=kc[(kc.baseline_A_hz>0)&(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)==0)].sort_values('baseline_A_hz',ascending=False)
top=sel.index[:40]
d=e[e.pre.isin(top)&e.post.isin(m.index[m.type.isin(av)])].copy()
d['w']=d.w*10
print(len(d))
d[['pre','post','w']].to_feather('cand2.feather')
s,r=harness.forward(d[['pre','post','w']]);print(s.round(2).to_string())
