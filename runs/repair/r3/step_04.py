import pandas as pd
pd.set_option('display.width',200)
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')['type'];c=n.set_index('idx')['class']
h=n[n.baseline_odor_DM1_hz>150];print(h['class'].value_counts().head(8));print(h.type.value_counts().head(8))
a=n[n.baseline_odor_DM1_hz>0];print(a['class'].value_counts().head(8))
big=e[e.w.abs()>=1000].copy();big['pt']=big.pre.map(t).values;big['qt']=big.post.map(t).values
print(len(big));print(big.groupby(['pt','qt']).w.agg(['count','mean']).sort_values('count').tail(15))
# ORN DM1 outputs
o=e[e.pre.map(t).values=='ORN_DM1'].copy();o['qt']=o.post.map(t).values
print(o.groupby('qt').w.agg(['count','sum']).sort_values('sum').tail(10))
