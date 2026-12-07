import pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx');e=pd.read_feather('edges.feather')
av=[9,66,459,2512,129202,129203,129643,130335,131995,133734]
ap=[655,1304,1657,3469,3505,3911,15063,18711,20970,23133,25548,28030,33097,42307,125397,129201,129664,129766,130104,142126]
print(n.loc[av]);print(n.loc[ap])
for name,g in(('av',av),('ap',ap)):
    s=e[e.post.isin(g)]
    print(name,len(s));s=s.assign(a=n.baseline_A_hz.reindex(s.pre).values,b=n.baseline_B_hz.reindex(s.pre).values,c=n.baseline_C_hz.reindex(s.pre).values,d=n.baseline_D_hz.reindex(s.pre).values)
    print(s.sort_values('w',key=abs,ascending=False).head(25 if name=='ap' else 40).to_string())
