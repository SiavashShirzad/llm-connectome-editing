import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather')
print({k:(v if not isinstance(v,(list,dict)) else type(v)) for k,v in s.items() if k!='relay_neurons_idx'})
print(str(s['odors'])[:300])
pn=np.array(s['relay_neurons_idx'])
od=['DM1','DA1','V','DL5']; B=n[[f'baseline_odor_{o}_hz' for o in od]]
ep=e[e.post.isin(pn)]
print('edges into PN',len(ep), 'pos',(ep.w>0).sum())
ep=ep.assign(pr=B.mean(axis=1).reindex(ep.pre).values)
ep['c']=ep.w*ep.pr
g=ep.groupby('pre').agg(c=('c','sum'),k=('w','size'),w=('w','sum'),pr=('pr','first')).sort_values('c',ascending=False)
print(g.head(15));print(g.tail(8))
print('PN rates',B.reindex(pn).mean().values)
