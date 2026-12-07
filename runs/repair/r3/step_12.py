import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')['type'];c=n.set_index('idx')['class']
m=e.pre.map(t).isin(['lLN1_bc','lLN2X12']).values&e.post.map(c).isin(['ALPN','ALLN']).values
d=e[m][['pre','post','w']].copy();d['w']=(d.w*0.2).round()
d.to_feather("d12.feather")
s,r=H.forward(d);print(len(d));print(s)
