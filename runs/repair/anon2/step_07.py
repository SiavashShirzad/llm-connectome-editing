import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=np.array(s['relay_neurons_idx']); od=n.iloc[:,:4]; m=od.mean(axis=1)
inp=set().union(*[set(v['driven_input_idx']) for v in s['odors'].values()])
pi=e[e.post.isin(pn)].copy(); pi['pr']=m.reindex(pi.pre).values; pi['f']=pi.w*pi.pr
c=pi.groupby('pre').agg(f=('f','sum'),w=('w','sum'),k=('w','size')).sort_values('f')
c['r']=m.reindex(c.index); c['inp']=c.index.isin(inp)
c['totout']=e.groupby('pre').w.size().reindex(c.index)
print(c.tail(12)); print(c.head(6))
print('inputs rate',m.reindex(list(inp)).describe()[['mean','min','max']].values)
