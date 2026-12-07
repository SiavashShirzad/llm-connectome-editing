import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
t=n.set_index('idx').type
e['pt']=e.pre.map(t);e['qt']=e.post.map(t)
pn=n[n.type.str.contains('PN$',na=False)&n.type.str.contains('_')]
print(len(pn), pn.type.nunique(), pn.superclass.value_counts().to_dict())
ip=e[e.post.isin(pn.idx)]
ip=ip.assign(src=ip.pt.str.extract(r'^(ORN|lLN|[A-Za-z]+)')[0])
g=ip.groupby('src').w.agg(['count','sum']).sort_values('count',ascending=False)
print(g.head(12))
# per-pn-type input: ORN own vs other, inhib
ip['own']=ip.pt.str.replace('ORN_','')+'' 
d=ip[ip.pt.str.startswith('ORN_')]
d['glo']=d.pt.str[4:]; d['pg']=d.qt.str.split('_').str[0]
print(d.groupby(d.glo==d.pg).w.agg(['count','sum','mean']))
print(d[d.glo!=d.pg].groupby('qt').w.sum().sort_values().tail(5))
print(ip.groupby(ip.w>0).w.agg(['count','sum']))
