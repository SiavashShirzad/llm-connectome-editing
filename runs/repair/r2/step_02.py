import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('').values
pre_t=t[e.pre.values]; post_t=t[e.post.values]
m=(pre_t=='ORN_DM1')
s=e[m].copy(); s['pt']=post_t[m]
g=s.groupby('pt').w.agg(['count','sum','max']).sort_values('sum',ascending=False)
print(g.head(10)); print(g.tail(5))
# top |w| edges overall
a=e.w.abs().values; idx=np.argsort(-a)[:15]
for i in idx: print(e.pre[i],t[e.pre[i]],e.post[i],t[e.post[i]],e.w[i])
print((a>200).sum(),(a>100).sum())
# rate of top firing neurons by type
r=n.baseline_odor_DM1_hz
print(n.assign(t=t).groupby('t').baseline_odor_DM1_hz.agg(['count','mean']).query('count>0').sort_values('mean',ascending=False).head(12))
