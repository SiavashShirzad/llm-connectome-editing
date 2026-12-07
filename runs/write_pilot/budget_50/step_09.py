import pandas as pd
n=pd.read_feather('neurons.feather').set_index('idx'); e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell'].copy()
kc['o']=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
act=kc[kc.baseline_A_hz>0]
print(len(act), (act.o==0).sum(), ((act.o>0)&(act.baseline_A_hz>=3*act.o)).sum(), ((act.o>0)&(act.baseline_A_hz<3*act.o)).sum())
print(act[act.o>0][['baseline_A_hz','o']].describe().loc[['mean','50%','max']])
print(n.loc[[8463,246,7217,1746],['type']].T)
