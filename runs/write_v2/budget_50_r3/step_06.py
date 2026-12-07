exec(open('step_02.py').read().split("d=build")[0])
cnt=(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]>0).sum(axis=1)
t1=kc[(kc.baseline_A_hz>0)&(cnt==0)]
t2=kc[(kc.baseline_A_hz>0)&(cnt==1)&(kc.baseline_D_hz==0)]
d=build(10,1,pd.concat([t1,t2]).idx)
d=d[d.w!=e.set_index(['pre','post']).w.reindex(pd.MultiIndex.from_frame(d[['pre','post']])).values]
d=pd.concat([d,build(10,0,t1.idx).pipe(lambda x:x[x.post.isin(n[n.type.isin(ap)].idx)])]).drop_duplicates(['pre','post'],keep='last')
print(len(d))
s,r=harness.forward(d);print(s)
d.to_feather('cand6.feather')
