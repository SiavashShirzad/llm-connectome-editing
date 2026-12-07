import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
R=lambda o:kc['baseline_%s_hz'%o]
sel=kc[(R('A')>0)&(R('B')==0)&(R('C')==0)&(R('A')>=4*R('D'))]
av=n[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].idx
ap=n[n.type.isin(['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'])].idx
s=e[e.pre.isin(sel.idx)&e.post.isin(av)].copy(); s['w']=s.w*10
t=e[e.pre.isin(sel.idx)&e.post.isin(ap)].copy(); t['w']=t.w*0
d=pd.concat([s,t]);print(len(d))
r,_=harness.forward(d);print(r)
d.to_feather('cand5.feather')
