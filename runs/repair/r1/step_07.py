import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
c=n['class'].values; nt=n.consensus_nt.values
pc=c[e.pre.values]; qc=c[e.post.values]; ex=e.w.values>0
for name,m in [('ALLN>ALLN ex',(pc=='ALLN')&(qc=='ALLN')&ex),('ALLN>ALPN ex',(pc=='ALLN')&(qc=='ALPN')&ex),('ALPN>ALLN ex',(pc=='ALPN')&(qc=='ALLN')&ex),('ALLN>ALLN inh',(pc=='ALLN')&(qc=='ALLN')&~ex),('ALLN>ALPN inh',(pc=='ALLN')&(qc=='ALPN')&~ex)]:
  print(name,m.sum(),e.w.values[m].sum())
m=(pc=='ALLN')&(qc=='ALLN')&ex
d=e[m][['pre','post']].copy();d['w']=0.0
s,r=H.forward(d);print(s)
