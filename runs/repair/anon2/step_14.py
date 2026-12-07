import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=set(s['relay_neurons_idx']); m=n.iloc[:,:4].mean(axis=1)
a=e[e.post.isin(pn)&(e.w>0)&~e.pre.isin(pn)].copy(); a['f']=a.w*m.reindex(a.pre).values
top=a.groupby('pre').f.sum().sort_values(ascending=False).index[:70]
d=a[a.pre.isin(top)&(a.w>=10)].copy(); d['w']=0.0; print(len(d))
d[['pre','post','w']].to_feather('d14.feather')
summ,r=H.forward(d[['pre','post','w']]); print(summ)
