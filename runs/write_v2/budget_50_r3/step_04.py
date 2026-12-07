exec(open('step_02.py').read().split("d=build")[0])
sel=kc[(kc.baseline_A_hz>0)&(kc.baseline_D_hz==0)]
print(len(sel))
d=build(10,0,sel.idx);print(len(d))
s,r=harness.forward(d);print(s)
