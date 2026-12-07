import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=set(s['relay_neurons_idx']); od=n.iloc[:,:4]
mn=od.min(axis=1); 
for t in [100,200,300,350]: print(t,(mn>t).sum())
H=mn.index[mn>300]
print(n.loc[H,['baseline_giant_fibre_hz','baseline_backward_walk_hz']].describe().loc[['mean','min','max']])
print(pd.Series(od.loc[H].mean(axis=1)).describe()[['mean','std','min','max']])
eo=e[e.pre.isin(H)]; ei=e[e.post.isin(H)]
print('out',len(eo),'E frac',(eo.w>0).mean(),'mean|w|',eo.w.abs().mean(),'vs all',e.w.abs().mean())
print('pre sign E count',(eo.groupby('pre').w.mean()>0).sum(),len(H))
print('targets in PN',eo.post.isin(pn).mean(),'targets in H',eo.post.isin(H).mean())
print('in edges',len(ei),'from PN',ei.pre.isin(pn).mean(),'from H',ei.pre.isin(H).mean(),'mean w',ei.w.mean(),'mean|w|',ei.w.abs().mean())
# in-degree of H vs overall
print('indeg H',ei.groupby('post').size().mean(),'overall',e.groupby('post').size().mean())
print(od.loc[H].describe().loc[['mean']])
np.save('/tmp/claude-1000/s/547200860832/scratchpad/H.npy',np.array(H))
