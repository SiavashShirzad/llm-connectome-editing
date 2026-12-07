import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
R=lambda o:kc['baseline_%s_hz'%o]
sel=kc[(R('A')>0)&(R('B')==0)&(R('C')==0)&(R('A')>=2*R('D'))]
av=n[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].idx
m18=n[n.type=='MBON18'].idx
f=float(sys.argv[1])
s=e[e.pre.isin(sel.idx)&e.post.isin(av)].copy(); s['w']=s.w*10
# MBON18 inputs from A-active KCs: scale by f (zero for sel)
aa=kc[R('A')>0]
t=e[e.pre.isin(aa.idx)&e.post.isin(m18)].copy(); t['w']=np.where(t.pre.isin(sel.idx),0,np.where(t.pre.isin(kc[(R('B')==0)&(R('C')==0)].idx),0.1*t.w,0.65*t.w))
d=pd.concat([s,t]);print(len(d),len(t))
r,_=harness.forward(d);print(r)
d.to_feather('cand10.feather')
