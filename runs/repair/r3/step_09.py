import pandas as pd
pd.set_option('display.width',200)
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')['type'];c=n.set_index('idx')['class']
AL=['ALPN','ALLN','olfactory','ALIN','ALON']
e['pc']=e.pre.map(c).values;e['qc']=e.post.map(c).values
x=e[e.pc.isin(AL)&e.qc.isin(AL)].copy()
x['pt']=x.pre.map(t).values;x['qt']=x.post.map(t).values
x['a']=x.w.abs()
print(x.sort_values('a').tail(25)[['pt','qt','w']])
print(x.groupby(['pc','qc']).a.agg(['count','mean','median']))
