import pandas as pd
pd.set_option('display.width',200)
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
c=n.set_index('idx')['class'];s=n.set_index('idx')['sign'];nt=n.set_index('idx')['consensus_nt']
e['pc']=e.pre.map(c).values;e['qc']=e.post.map(c).values
x=e[(e.pc=='ALLN')&e.qc.isin(['ALPN','ALLN'])].copy();x['nt']=x.pre.map(nt).values;x['a']=x.w.abs()
print(x.groupby(['qc','nt']).a.agg(['count','mean','median','sum']))
# global: abs weight by nt
e['nt']=e.pre.map(nt).values;e['a']=e.w.abs()
print(e.groupby('nt').a.agg(['count','mean','median']))
