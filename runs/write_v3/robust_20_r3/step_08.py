import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ty=n.set_index('idx').type
app=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'];av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell']
o=kc[["baseline_B_hz","baseline_C_hz","baseline_D_hz"]].max(axis=1)
sel=kc[(kc.baseline_A_hz>0)&(o<=12)&(kc.baseline_A_hz>1.5*o)]
print(sel.baseline_A_hz.describe()[['mean','max']].tolist())
d=e[e.pre.isin(sel.idx)&e.post.isin(n[n.type.isin(app+av)].idx)].copy()
d['t']=d.post.map(ty)
d['o']=d.pre.map(o)
m=np.where(d.o<=2,10,5)
d['w']=np.where(d.t.isin(av),d.w*m,0.0)
d=d[['pre','post','w']].reset_index(drop=True);print(len(d))
d.to_feather('delta_08.feather')
s,r=harness.forward(d);print(s.round(2).to_string())
