exec(open('step_02.py').read().split("d=build")[0])
cnt=(kc[['baseline_B_hz','baseline_C_hz','baseline_D_hz']]>0).sum(axis=1)
sel=kc[(kc.baseline_A_hz>0)&(cnt<=1)]
print(len(sel), (cnt[kc.baseline_A_hz>0]).value_counts().to_dict())
d=build(10,0,sel.idx);print(len(d))
s,r=harness.forward(d);print(s)
