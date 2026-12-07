import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');kc=n[n['class']=='Kenyon_Cell']
R=kc[['baseline_%s_hz'%o for o in 'ABCD']].values
a=R[:,0]>0
for j,o in enumerate('BCD',1): print(o,'overlap',(a&(R[:,j]>0)).sum())
print('A rate dist',np.percentile(R[a,0],[10,50,90,100]))
print('A&notB&notC',(a&(R[:,1]==0)&(R[:,2]==0)).sum(),'A&notD',(a&(R[:,3]==0)).sum())
