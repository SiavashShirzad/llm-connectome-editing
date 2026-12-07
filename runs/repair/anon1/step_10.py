import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np, json
e=pd.read_feather('edges.feather');s=json.load(open('stimuli.json'));pns=set(s['relay_neurons_idx'])
i=e[e.post.isin(pns)&~e.pre.isin(pns)]
cnt=i.groupby('pre').size();hubs=set(cnt[cnt>50].index)
d=i[i.pre.isin(hubs)&(i.w>0)].copy();d['w']=0.0
print(len(hubs),len(d))
d.to_feather('cand10.feather')
sm,r=H.forward(d);print(sm)
