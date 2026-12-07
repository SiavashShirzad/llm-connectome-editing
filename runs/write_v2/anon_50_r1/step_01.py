import pandas as pd, json
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
od=json.load(open('odors.json'))
inp={o:set(int(i) for k in d for i in k.split(',')) for o,d in od.items()}
print({o:len(s) for o,s in inp.items()})
others=inp['B']|inp['C']|inp['D']
Aonly=inp['A']-others; print('Aonly',sorted(Aonly))
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
ap=[655,1304,1657,3469,3505,3911,15063,18711,20970,23133,25548,28030,33097,42307,125397,129201,129664,129766,130104,142126]
for a in av:
    s=e[e.post==a]; s=s.assign(fa=n.loc[s.pre,'baseline_A_hz'].values,fb=n.loc[s.pre,'baseline_B_hz'].values)
    print(a,len(s),'w+',s[s.w>0].w.sum(),'w-',s[s.w<0].w.sum())
    print(s.sort_values('w',key=abs,ascending=False).head(4)[['pre','w','fa','fb']].values.tolist())
print('out of Aonly:',e[e.pre.isin(Aonly)].groupby('pre').size().to_dict())
