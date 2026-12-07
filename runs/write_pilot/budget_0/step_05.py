import pandas as pd
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=n.set_index('idx')
kc=T[T['class']=='Kenyon_Cell']
other=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
only=set(kc[(kc.baseline_A_hz>0)&(other==0)].index)
print('APL',n[n.type=='APL'][['idx']+[f'baseline_{o}_hz' for o in 'ABCD']].values.tolist())
for t in ['MBON14','MBON01','MBON05','MBON06','MBON03','MBON22','MBON07']:
    tid=n[n.type==t].idx.tolist()
    for i in tid:
        ee=e[e.post==i]
        r=[]
        for o in 'ABCD':
            f=ee.pre.map(T['baseline_%s_hz'%o])
            r.append(round((ee.w*f).sum()/1000,1))
        r2=round((ee.w*ee.pre.map(T.baseline_A_hz)*ee.pre.isin(only)).sum()/1000,1)
        print(t,i,'net/1000 A,B,C,D',r,'rate',[T.loc[i,'baseline_%s_hz'%o] for o in 'ABCD'],'Aonly',r2)
