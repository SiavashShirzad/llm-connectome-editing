import pandas as pd
n=pd.read_feather('neurons.feather')
kc=n[n['class']=='Kenyon_Cell'].set_index('idx')
b=kc[[f'baseline_{o}_hz' for o in 'ABCD']];o=b[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
for r in [2,3,5]:
    s=b[(b.baseline_A_hz>0)&(b.baseline_A_hz>=r*o)&(o>0)];print(r,len(s),s.baseline_A_hz.sum(),o[s.index].sum())
print(b[b.baseline_A_hz>0].baseline_A_hz.describe())
