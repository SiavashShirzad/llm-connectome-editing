import pandas as pd
pd.set_option('display.width',200)
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
a=n[n['class']=='ALLN']
g=a.groupby('type').agg(k=('idx','size'),nt=('consensus_nt',lambda x:x.mode()[0]),sg=('sign','mean'),r=('baseline_odor_DM1_hz','mean'),r2=('baseline_odor_DA1_hz','mean'))
print(g.sort_values('k').tail(25))
