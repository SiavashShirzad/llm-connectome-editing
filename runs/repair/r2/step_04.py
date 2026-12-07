import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('').values
pre=e.pre.values;post=e.post.values
isLN=pd.Series(t).str.match(r'^(lLN|il3LN|v2LN|ALBN|APL|l2LN|M_l2|vLN|M_)').values
isPN=pd.Series(t).str.contains(r'(lPN|adPN|ilPN|lvPN)$').values&~pd.Series(t).str.startswith(('LH','WED','CB')).values
isORN=pd.Series(t).str.startswith('ORN').values
m=isLN[pre]&(isPN[post]|isLN[post])
d=pd.DataFrame({'type':t[pre[m]],'nt':n.consensus_nt.values[pre[m]],'w':e.w.values[m],'pn':isPN[post[m]]})
g=d.groupby(['type','nt']).agg(n=('w','size'),s=('w','sum'),pnw=('w',lambda x:0)).reset_index()
g2=d[d.pn].groupby('type').w.sum().rename('toPN')
g=g.set_index('type').join(g2).sort_values('s')
pd.set_option('display.width',200);pd.set_option('display.max_rows',100)
print(g.drop(columns='pnw').to_string())
