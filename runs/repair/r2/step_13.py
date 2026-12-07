import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
ts=n.type.fillna('');t=ts.values
R=np.load('r11.npy');r=R[:,0]
d11=pd.read_feather('d11.feather')
key=lambda a:a.pre.values.astype(np.int64)*200000+a.post.values
e=e[~np.isin(key(e),key(d11))]
ispn=ts.str.match(r'^(D|V|VA|VM|VL|DC|DL|DM|DP|VC)[A-Z0-9]*[a-z]*_(l|ad|il|lv|v)?PN$|^V_ilPN').values
print(ispn.sum())
x=pd.DataFrame({'t':t[ispn],'r':r[ispn]}).groupby('t').r.agg(['count','mean']).sort_values('mean',ascending=False)
print(x.head(8)); print((x['mean']>20).sum(), len(x))
tg=np.where(ispn&(r>20)&(ts!='DM1_lPN').values)[0]
m=np.isin(e.post.values,tg)
d=e[m].copy(); d['pt']=t[d.pre]; d['c']=d.w*r[d.pre]
g=d.groupby('pt').agg(n=('w','size'),w=('w','sum'),c=('c','sum')).sort_values('c',ascending=False)
print(g.head(10))
