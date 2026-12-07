exec(open('step_02.py').read().split("d=build")[0])
cnt=(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]>0).sum(axis=1)
t1=kc[(kc.baseline_A_hz>0)&(cnt==0)]
t2=kc[(kc.baseline_A_hz>0)&(cnt==1)&(kc.baseline_D_hz==0)]
print(len(t1),len(t2))
d=pd.concat([build(10,0,t1.idx),build(10,1,t2.idx)]);print(len(d))
s,r=harness.forward(d);print(s)
