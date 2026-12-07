import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');s=json.load(open('stimuli.json'))
e=pd.read_feather('edges.feather')
pn=set(s['relay_neurons_idx'])
B=n.iloc[:,:4]; mn=B.min(axis=1); H=set(mn[mn>250].index)
own=set(); [own.update(s['odors'][k]['own_channel_idx'] if 'own_channel_idx' in s['odors'][k] else []) for k in s['odors']]
print(list(s['odors']['odor_DM1'].keys()), len(own))
hh=e[e.pre.isin(H)&e.post.isin(H)]
print(np.percentile(hh.w,[0,1,5,25,50,75,95,99,100]))
print('abs>100 count',(hh.w.abs()>100).sum(),len(hh))
print('whole-graph pct |w|',np.percentile(e.w.abs(),[50,90,99,99.9,99.99]))
# H neurons in-degree / own
hpn=H&pn; print('hi PN',len(hpn),'hi PN in own',len(hpn&own),'own total',len(own))
# connectivity PN-PN among hi
pp=hh[hh.pre.isin(pn)&hh.post.isin(pn)]; print('PN->PN in hi',len(pp),pp.w.mean())
# hi non-PN
hn=H-pn; print('hi nonPN',len(hn))
a=hh[hh.pre.isin(hn)]; print('nonPN->hi w',a.w.describe()[['count','mean','min','max']].values,(a.w>0).mean())
b=hh[hh.pre.isin(pn)]; print('PN->hi w',b.w.describe()[['count','mean','min','max']].values)
# total in-degree of hi neurons from H, positive sum
ps=hh.groupby('post').w.sum(); print('net H input per H neuron',ps.describe()[['mean','min','50%','max']].values)
