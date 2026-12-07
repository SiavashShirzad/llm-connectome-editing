import pandas as pd,numpy as np
n=pd.read_feather('neurons.feather')
for k in [1,11,12,14]:
    x=n[f'trial_{k}_hz'].values
    print(k,(x>100).sum(),(x>140).sum(),(x>1).sum(),np.sort(x)[-8:].round())
