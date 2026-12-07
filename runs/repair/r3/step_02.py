import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
c=n.set_index('idx')['class'];nt=n.set_index('idx')['consensus_nt']
e['pc']=e.pre.map(c).values;e['qc']=e.post.map(c).values
al=e[e.pc.isin(['olfactory','ALPN','ALLN'])&e.qc.isin(['olfactory','ALPN','ALLN'])]
g=al.groupby(['pc','qc']).w.agg(['count','sum','mean',lambda x:(x>0).mean(),'max','min']);print(g)
print(n[n['class']=='ALLN'].groupby('consensus_nt').size())
print(n[n['class']=='ALLN'].sign.value_counts())
print(n[n['class']=='ALPN'].groupby('consensus_nt').size())
