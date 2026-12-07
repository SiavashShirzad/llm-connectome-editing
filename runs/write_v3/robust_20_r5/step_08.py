import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx');m=n[n['class']=='MBON'].set_index('idx')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
o=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
top=kc[(kc.baseline_A_hz>=2)&(kc.baseline_A_hz>=3*o)].index
tav=kc[(kc.baseline_A_hz>=1)&(o==0)].index
a=e[e.pre.isin(top.union(tav))&e.post.isin(m.index[m.type.isin(av)])].copy()
a['w']=a.w*np.where(a.pre.isin(tav),10,5)
b=e[e.pre.isin(top)&e.post.isin(m.index[m.type.isin(ap)])].copy();b['w']=0
d=pd.concat([a,b])[['pre','post','w']];print(len(a),len(b))
d.to_feather('cand8.feather')
s,r=harness.forward(d);print(s.round(2).to_string())
