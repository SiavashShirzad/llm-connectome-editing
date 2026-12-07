import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
c=n.set_index('idx')['class'];nt=n.set_index('idx')['consensus_nt']
m=(e.pre.map(c).values=='ALLN')&(e.pre.map(nt).values=='acetylcholine')&e.post.map(c).isin(['ALPN','ALLN']).values
d=e[m][['pre','post','w']].copy();d['w']=(d.w*0.2).round()
d.to_feather("d11.feather")
s,r=H.forward(d);print(len(d));print(s)
