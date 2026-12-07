import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather'); pn=set(s['relay_neurons_idx'])
mn=n.iloc[:,:4].min(axis=1); Hs=set(mn[mn>250].index)
for c in ['giant_fibre','backward_walk']:
    r=n[f'baseline_{c}_hz']; print(c,'active',(r>0).sum(),'H active',sum(r[list(Hs)]>0),'H>50',sum(r[list(Hs)]>50))
r=n.baseline_giant_fibre_hz; print(r[list(Hs)].sort_values(ascending=False).head(8).values)
m=e.pre.isin(Hs)&(e.w>0)
d=e[m]; print(len(d),'to PN',d.post.isin(pn).sum(),'to H',d.post.isin(Hs).sum())
# post rates after edit 05
r5=np.load('rates05.npy'); print(r5[:3,:])
print('post total outdeg by tgt type')
