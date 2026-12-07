import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ap=['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19']
kc=n[n['class']=='Kenyon_Cell']
onlyA=kc[(kc.baseline_A_hz>0)&(kc.baseline_B_hz==0)&(kc.baseline_C_hz==0)&(kc.baseline_D_hz==0)]
d=pd.read_feather('/tmp/claude-1000/s/547200860832/scratchpad/d2.feather')
x=e[e.pre.isin(onlyA.idx)&e.post.isin(n[n.type.isin(ap)].idx)].copy(); x['w']=0
print(len(x), (e.merge(x[['pre','post']]).w).sum())
d=pd.concat([d,x[['pre','post','w']]])
s,r=harness.forward(d); print(len(d)); print(s)
d.to_feather('/tmp/claude-1000/s/547200860832/scratchpad/d3.feather')
