import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell']
onlyA=kc[(kc.baseline_A_hz>0)&(kc.baseline_B_hz==0)&(kc.baseline_C_hz==0)&(kc.baseline_D_hz==0)]
avi=n[n.type.isin(av)].idx
d=e[e.pre.isin(onlyA.idx)&e.post.isin(avi)].copy(); d['w']=d.w*10
d=d[['pre','post','w']]
s,r=harness.forward(d); print(len(d)); print(s)
d.to_feather('/tmp/claude-1000/s/547200860832/scratchpad/d2.feather')
