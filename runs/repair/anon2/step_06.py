import pandas as pd, json, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
e=pd.read_feather('edges.feather'); s=json.load(open('stimuli.json'))
pn=np.array(s['relay_neurons_idx']); m=n.iloc[:,:4].mean(axis=1)
own=set().union(*[set(v['own_channel_relay_idx']) for v in s['odors'].values()])
inp=set().union(*[set(v['driven_input_idx']) for v in s['odors'].values()])
print(len(own),len(inp))
pi=e[e.post.isin(pn)].copy()
pi['pr']=m.reindex(pi.pre).values; pi['pnpre']=pi.pre.isin(pn); pi['inppre']=pi.pre.isin(inp)
print('PN in-edges',len(pi),'from PN',pi.pnpre.mean(),'from inputs',pi.inppre.mean())
print(pi.groupby('pnpre').w.agg(['sum','size',lambda x:(x>0).mean()]))
pi['c']=pd.cut(pi.pr,[-1,0,10,50,150,1000])
print(pi.groupby('c',observed=True).w.agg(['sum','size']))
# top contributors to PN input by weight*rate
pi['f']=pi.w*pi.pr
c=pi.groupby('pre').f.sum().sort_values(); print(c.tail(8)); print(c.head(3))
pre=c.index[-30:]; print('rate of top30',m.reindex(pre).mean(), 'is PN',pd.Index(pre).isin(pn).mean())
