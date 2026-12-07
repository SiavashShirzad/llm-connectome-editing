import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather')
mn=n.iloc[:,:4].min(axis=1); Hs=set(mn[mn>250].index)
d=e[e.pre.isin(Hs)&e.post.isin(Hs)&(e.w>0)].copy(); d['w']=(d.w*0.03).round().astype(e.w.dtype)
print(len(d))
summ,rates=H.forward(d[['pre','post','w']]); print(summ)
np.save('rates09.npy',np.asarray(rates))
