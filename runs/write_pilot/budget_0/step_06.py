import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import pandas as pd, numpy as np, harness
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
T=n.set_index('idx')
kc=T[T['class']=='Kenyon_Cell']
other=kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']].max(axis=1)
only=set(kc[(kc.baseline_A_hz>0)&(other==0)].index)
TARGET=15.0
rows=[]
for t in ['MBON01','MBON05','MBON06']:
    for i in n[n.type==t].idx:
        ee=e[e.post==i].copy()
        ee['new']=ee.w.astype(float)
        m=ee.pre.isin(only)&(ee.w>0)
        ee.loc[m,'new']=ee.w[m]*10
        apl=(ee.pre.map(T.type)=='APL')
        def net(col):
            return {o:(ee[col]*ee.pre.map(T['baseline_%s_hz'%o])).sum()/1000 for o in 'ABCD'}
        kcA=(ee.new*ee.pre.map(T.baseline_A_hz))[~apl].sum()/1000
        aplA=(ee.w*ee.pre.map(T.baseline_A_hz))[apl].sum()/1000   # negative
        s=(kcA-TARGET)/(-aplA)
        s=min(max(s,0),1)
        ee.loc[apl,'new']=ee.w[apl]*s
        print(t,i,'s=%.2f'%s,{o:round(v,1) for o,v in net('new').items()})
        rows.append(ee[(ee.new!=ee.w)][['pre','post','new']].rename(columns={'new':'w'}))
d=pd.concat(rows).reset_index(drop=True)
d['w']=d.w.round(3)
print(len(d),'edges changed; APL edges',(d.pre.map(T.type)=='APL').sum())
d.to_pickle('/tmp/claude-1000/s/547200860832/scratchpad/d.pkl') if False else None
harness.save_edit(d)
