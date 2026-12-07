import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
d=pd.read_feather('d5.feather');print(len(d));harness.save_edit(d)
