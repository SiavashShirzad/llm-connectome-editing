import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
s=n.set_index('idx')['sign'];c=n.set_index('idx')['class']
e['ps']=e.pre.map(s).values;e['pc']=e.pre.map(c).values
e['ws']=(e.w>0).astype(int)-(e.w<0)
print(pd.crosstab(e.ps,e.ws))
b=e[e.ps*e.ws==-1];print(b.groupby('pc').size().sort_values().tail(8))
