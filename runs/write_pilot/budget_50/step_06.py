import pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather')
e['rt']=e.pre.map(n.type); e['pt']=e.post.map(n.type)
for src in ['MBON06','MBON01','MBON05','MBON03','MBON04']:
    s=e[(e.rt==src)&e.pt.str.startswith('MBON')]
    print(src, s.groupby('pt').w.agg(['size','sum']).to_dict('index'))
