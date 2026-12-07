import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')['type'];c=n.set_index('idx')['class']
a=n[(n['class']=='ALLN')&(n.consensus_nt=='acetylcholine')]
g=a.groupby('type').agg(k=('idx','size'),r=('baseline_odor_DM1_hz','mean'),gf=('baseline_giant_fibre_hz','mean'));print(g[g.r>5])
types=g.index[(g.r>50)&g.index.str.startswith("lLN")]
m=e.pre.map(t).isin(types).values&e.post.map(c).isin(['ALPN','ALLN']).values
d=e[m][['pre','post','w']].copy();d['w']=(d.w*0.05).round()
d.to_feather("d15.feather")
s,r=H.forward(d);print(list(types),len(d));print(s)
