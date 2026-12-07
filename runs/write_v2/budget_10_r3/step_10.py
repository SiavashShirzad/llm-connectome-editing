import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
d=pd.read_feather('delta_try.feather'); harness.save_edit(d); print(len(d))
