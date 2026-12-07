import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather')
d=pd.read_feather('d02.feather')
s=e[(e.pre.map(n.type)=='MBON06')&(e.post.map(n.type)=='MBON14')].copy(); s['w']*=10
d=pd.concat([d,s[['pre','post','w']]]); d.to_feather('d07.feather'); print(len(d))
summ,r=harness.forward(d); print(summ)
