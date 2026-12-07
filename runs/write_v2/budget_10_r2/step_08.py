import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd
d=pd.read_feather('/tmp/claude-1000/s/547200860832/scratchpad/d7.feather')
harness.save_edit(d); print(len(d))
