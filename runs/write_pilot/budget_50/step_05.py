import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx')
d=pd.read_feather('d02.feather')
summ,r=harness.forward(d)
r['type']=n.type
m=r[r.type.str.startswith('MBON')&(r.A>0)]
print(m.sort_values('A').to_string())
