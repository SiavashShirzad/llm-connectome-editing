import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
other=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].sum(axis=1)
sel=kc[(kc.baseline_A_hz>=4)&(other==0)].index
tg=n[n.type.isin(['MBON01','MBON05'])].idx
d=e[e.pre.isin(sel)&e.post.isin(tg)&(e.w>0)].copy()
print(len(sel),len(d),d.w.describe().round(1).to_dict())
d['w']=d.w*10.0
d=d[['pre','post','w']].reset_index(drop=True)
print(d.groupby('post').w.agg(['count','sum']))
harness.save_edit(d)
