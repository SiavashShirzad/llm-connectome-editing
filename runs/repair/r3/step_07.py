import pandas as pd
pd.set_option('display.width',200)
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')['type'];c=n.set_index('idx')['class']
for T in ['lLN1_bc','lLN2X12']:
    ids=set(n.idx[n.type==T])
    i=e[e.post.isin(ids)].copy();i['pt']=i.pre.map(t).values
    print(T,'IN',len(i));print(i.groupby('pt').w.agg(['count','sum','mean']).sort_values('sum').iloc[[0,1,2,-5,-4,-3,-2,-1]])
    o=e[e.pre.isin(ids)].copy();o['qt']=o.post.map(t).values;o['qc']=o.post.map(c).values
    print('OUT',len(o));print(o.groupby('qc').w.agg(['count','sum','mean']).sort_values('sum').tail(5))
