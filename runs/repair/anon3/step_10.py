import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather'); pn=set(s['relay_neurons_idx'])
mn=n.iloc[:,:4].min(axis=1); Hs=set(mn[mn>250].index)
r=np.load('rates09.npy')[:,:4]
res=np.array([i for i in np.where((r[:,1:3]>100).all(1))[0]]); print('active>100 both DA1,V',len(res),'inH',len(set(res)&Hs),'PN',len(set(res)&pn))
nh=[i for i in res if i not in Hs]
base=n.iloc[:,:4].values
print('their baseline mean',base[nh].mean(0), 'edited',r[nh].mean(0))
S=set(nh); ei=e[e.post.isin(S)]
print('in edges',len(ei),'from S',ei.pre.isin(S).sum(),'from H',ei.pre.isin(Hs).sum(), 'S->S w mean',ei[ei.pre.isin(S)].w.mean())
# top excitatory presyn contributions to S using edited rates (mean DA1,V)
rm=r[:,1:3].mean(1); ei=ei.assign(c=ei.w*rm[ei.pre.values]); g=ei.groupby('pre').c.sum().sort_values(ascending=False)
print(g.head(10).values, [ (p in S, p in Hs, p in pn) for p in g.index[:10]])
