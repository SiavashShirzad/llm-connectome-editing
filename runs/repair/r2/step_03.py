import pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
t=n.type.fillna('').values
def grp(x):
    if x.startswith('ORN'):return 'ORN'
    if x.endswith('PN') and ('_' in x) and x.split('_')[0][:2] in('DM','DA','DL','DC','VA','VM','VC','DP','V','D','VL','VP','DP') and 'lPN' in x or x.endswith('adPN') or x.endswith('ilPN'):return 'PN'
    if x.startswith(('lLN','il3LN','v2LN','ALBN','APL','l2LN','M_l2','eLN','vLN')) :return 'LN'+('' )
    return None
G=np.array([grp(x) for x in t],dtype=object)
print(pd.Series(G).value_counts())
ps=G[e.pre.values];po=G[e.post.values]
d=pd.DataFrame({'a':ps,'b':po,'w':e.w.values}).dropna()
print(d.groupby(['a','b']).w.agg(['count','sum','mean']))
# LN nt
print(pd.crosstab(G[G=='LN'],n.consensus_nt.values[G=='LN']))
print('----')
L=(G=='LN')
x=pd.DataFrame({'t':t[L],'nt':n.consensus_nt.values[L]})
x['fam']=x.t.str.extract(r'^([A-Za-z0-9]+?[A-Za-z]*\d*[A-Za-z]*)')[0].str.replace(r'_.*','',regex=True)
print(pd.crosstab(x.t.str.split('_').str[0],x.nt).sort_values('acetylcholine',ascending=False).head(30))
