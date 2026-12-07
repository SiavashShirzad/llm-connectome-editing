import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=set(s['relay_neurons_idx']); od=n.iloc[:,:4]; m=od.mean(axis=1)
print({k:(len(v['input_idx']) if 'input_idx' in v else list(v.keys())) for k,v in s['odors'].items()})
hot=m[m>150].index
act=m[m>0].index
# postsyn of PNs
pe=e[e.pre.isin(pn)]
print('PN out edges',len(pe),'targets',pe.post.nunique(), 'sign E frac',(pe.w>0).mean())
t=pe.groupby('post').w.sum()
print('targets hot',t.index.isin(hot).mean(), 'hot frac of hot reached by PN', pd.Index(hot).isin(t.index).mean())
# PN rates
print('PN rate mean',m.reindex(list(pn)).mean(), (m.reindex(list(pn))>150).mean())
# for hot neurons: composition of inputs by presyn rate class
h=e[e.post.isin(hot)].copy(); h['r']=m.reindex(h.pre).values
h['c']=pd.cut(h.r,[-1,0,10,50,150,1000])
print(h.groupby('c',observed=True).w.agg(['sum','size']))
# PN-hot overlap
print('PN in hot',len(pn&set(hot)))
