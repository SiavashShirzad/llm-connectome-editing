import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
act={o:set(kc.index[kc['baseline_%s_hz'%o]>0]) for o in 'ABCD'}
spec=act['A']-act['B']-act['C']-act['D']
av=n[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].idx
ap=n[n.type=='MBON18'].idx
up=e[e.pre.isin(spec)&e.post.isin(av)].copy(); up['w']=up.w*10
dn=e[e.pre.isin(spec)&e.post.isin(ap)].copy(); dn['w']=0.0
d=pd.concat([up,dn])[['pre','post','w']].reset_index(drop=True)
print(len(up),len(dn),(up.w>0).all())
harness.save_edit(d)
