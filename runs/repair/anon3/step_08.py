import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather'); pn=set(s['relay_neurons_idx'])
mn=n.iloc[:,:4].min(axis=1); Hs=set(mn[mn>250].index)
r=np.load('rates07.npy')[:,:4]
hi=np.where((r>150).sum(1)>=1)[0]; print('>150 any',len(hi),'in H',len(set(hi)&Hs),'PN',len(set(hi)&pn))
res=np.array([i for i in hi if i not in Hs]); 
cnt=(r[res]>150).sum(1); print(np.bincount(cnt))
# what drive them: inputs from H
ei=e[e.post.isin(res)]; print('inputs to residual from H pos',ei[ei.pre.isin(Hs)&(ei.w>0)].shape[0],'of',len(ei))
# among residual, those >100 in >=3 odors
core=res[(r[res]>100).sum(1)>=2]; print('core resid',len(core), 'PN',len(set(core)&pn))
ec=e[e.pre.isin(set(core))]; print('core out edges',len(ec),'to PN',ec.post.isin(pn).sum(),'to core',ec.post.isin(set(core)).sum(), 'to H',ec.post.isin(Hs).sum())
# H rates now
print('H rates mean per odor',r[list(Hs)].mean(0))
