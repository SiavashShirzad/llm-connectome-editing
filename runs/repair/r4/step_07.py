import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx')
for ty in ['lLN1_bc','lLN1_a','lLN2T_b','lLN2X12','lLN2T_a']:
    ids=n[n.type==ty].idx
    o=e[e.pre.isin(ids)]; i=e[e.post.isin(ids)]
    print(ty,len(ids),n[n.type==ty].consensus_nt.iloc[0],'out',len(o),o.w.sum(),'in',len(i),i.w.sum())
    print(' out->',o.assign(q=o.post.map(t.type)).groupby('q').w.sum().abs().sort_values().tail(4).to_dict())
    print(' in<-',i.assign(q=i.pre.map(t.type)).groupby('q').w.sum().abs().sort_values().tail(4).to_dict())
