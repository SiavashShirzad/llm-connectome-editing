import pandas as pd
pd.set_option('display.width',200)
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
c=n.set_index('idx')['class'];t=n.set_index('idx')['type']
x=e[e.post.map(c).values=='ALPN'].copy();x['pc']=x.pre.map(c).values;x['pt']=x.pre.map(t).values
x['sg']=x.w>0
print(x.groupby(['pc','sg']).w.agg(['count','sum']).sort_values('count').tail(12))
y=x[(x.pc=='ALLN')]
print(y.groupby(['pt','sg']).w.agg(['count','sum']).sort_values('count').tail(15))
