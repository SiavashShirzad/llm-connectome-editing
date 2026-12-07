import pandas as pd, json, numpy as np
e=pd.read_feather('edges.feather');n=pd.read_feather('neurons.feather').set_index('idx')
s=json.load(open('stimuli.json'));pns=set(s['relay_neurons_idx'])
i=e[e.post.isin(pns)&~e.pre.isin(pns)]
g=i.groupby('pre').w.agg(['sum','size'])
tot=e.groupby('pre').w.agg(tot='sum',deg='size')
g=g.join(tot);g['frac']=g['size']/g.deg
print(g.sort_values('sum',ascending=False).head(15).to_string())
print(len(g),(g['size']>50).sum())
# for hubs: weights to PN vs to non-PN
for h in (869,133685,857,427):
    x=e[e.pre==h];print(h,'toPN mean',x[x.post.isin(pns)].w.mean(),'nonPN mean',x[~x.post.isin(pns)].w.mean(),'deg',len(x),'in',(e.post==h).sum())
