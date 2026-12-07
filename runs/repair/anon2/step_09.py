import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=set(s['relay_neurons_idx']); mn=n.iloc[:,:4].min(axis=1)
core=set(mn.index[mn>100])
d=e[e.pre.isin(core)&e.post.isin(pn)&(e.w>0)&~e.pre.isin(pn)].copy(); d['w']=0.0
print(len(d))
d.to_feather('d09.feather')
summ,r=H.forward(d[['pre','post','w']]); print(summ)
