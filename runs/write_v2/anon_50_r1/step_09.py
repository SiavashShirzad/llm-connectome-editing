import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
harness.save_edit(pd.read_feather('cand08.feather'))
