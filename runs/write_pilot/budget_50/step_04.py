import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx')
d=pd.read_feather('d02.feather')
summ,r=harness.forward(d)
print(type(r), getattr(r,'shape',None))
try:
    print(r.head() if hasattr(r,'head') else list(r)[:3])
except Exception as ex: print(ex)
