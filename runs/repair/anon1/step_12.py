import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather')
for c in ['baseline_giant_fibre_hz','baseline_backward_walk_hz']:
    print(c,(n[c]>0).sum(),n[c].max(),n[c].sum())
