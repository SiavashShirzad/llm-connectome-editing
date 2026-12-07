import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=['MBON01','MBON03','MBON04','MBON05','MBON06']
N=int(sys.argv[1])
kc=n[n['class']=='Kenyon_Cell']
s=e[e.post.isin([3911,125397])&e.pre.isin(kc.index)&(e.w>0)]
g=s.groupby('pre').w.sum()
t=pd.DataFrame({o:kc.loc[g.index,f'baseline_{o}_hz'] for o in 'ABCD'});t['sc']=t.A-t[['B','C','D']].mean(axis=1)
top=t[t.A>0].sort_values('sc',ascending=False).index[:N]
d1=s[s.pre.isin(top)].assign(w=0.0)
d2=e[e.pre.isin(top[:int(sys.argv[2])])&e.post.isin(n.index[n.type.isin(av)])].assign(w=lambda x:x.w*10)
delta=pd.concat([d1,d2])[['pre','post','w']]
print(len(delta))
summary,rates=harness.forward(delta);print(summary)
delta.to_feather('delta_try.feather')
