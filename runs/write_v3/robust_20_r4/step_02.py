import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.set_index('idx')
av=n[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].idx.tolist()
ap=[3911,125397]
isKC=t['class']=='Kenyon_Cell'
for a in av+ap:
    s=e[e.post==a]; k=s[s.pre.map(isKC)]
    kA=k[k.pre.map(t.baseline_A_hz)>0]
    print(a,t.type[a],'in',len(s),'kc',len(k),'activeKC',len(kA),'wsum_kc',k.w.sum(),'wA',kA.w.sum(), 'otherpre',s[~s.pre.map(isKC)].w.sum())
