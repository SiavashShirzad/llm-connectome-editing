import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather').set_index('idx')
mn=n.iloc[:,:4].min(axis=1)
for lo,hi in [(250,1e9),(180,250),(100,180)]:
    b=n[(mn>lo)&(mn<=hi)]
    print(lo,len(b),'GF>0',(b.baseline_giant_fibre_hz>0).sum(),'BW>0',(b.baseline_backward_walk_hz>0).sum(),'GF>20',(b.baseline_giant_fibre_hz>20).sum(),'BW>20',(b.baseline_backward_walk_hz>20).sum())
