import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
kc=n[n['class']=='Kenyon_Cell']
k=(kc[['baseline_%s_hz'%o for o in 'ABCD']]>0).astype(int)
sel=kc[(k.A==1)&(k.B==0)&(k.C==0)] if False else kc[(k.iloc[:,0]==1)&(k.iloc[:,3]==0)&((k.iloc[:,1]+k.iloc[:,2])<2)]
avi=n[n.type.isin(av)].idx
d=e[e.pre.isin(sel.idx)&e.post.isin(avi)].copy(); d['w']=d.w*10
d=d[['pre','post','w']]
s,r=harness.forward(d); print(len(d)); print(s)
d.to_feather('/tmp/claude-1000/s/547200860832/scratchpad/d7.feather')
