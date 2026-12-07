import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06'];ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
kc=n[n['class']=='Kenyon_Cell']
act=kc[(kc.baseline_A_hz>0)&(kc.baseline_B_hz==0)&(kc.baseline_C_hz==0)&(kc.baseline_D_hz==0)]
def build(fa,fp,sel):
    a=e[e.pre.isin(sel)&e.post.isin(n[n.type.isin(av)].idx)].copy(); a['w']=a.w*fa
    p=e[e.pre.isin(sel)&e.post.isin(n[n.type.isin(ap)].idx)].copy(); p['w']=p.w*fp
    return pd.concat([a,p])[['pre','post','w']]
d=build(10,0,act.idx)
print(len(d))
s,r=harness.forward(d);print(s)
d.to_feather('cand1.feather')
