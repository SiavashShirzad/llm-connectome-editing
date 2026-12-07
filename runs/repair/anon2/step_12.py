import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=set(s['relay_neurons_idx']); mn=n.iloc[:,:4].min(axis=1)
core=set(mn.index[mn>100])
a=e[e.pre.isin(pn)&e.post.isin(core)]; print(len(a),(a.w>0).mean())
d=a[a.w>0].copy(); d['w']=0.0
summ,r=H.forward(d[['pre','post','w']]); print(summ)
