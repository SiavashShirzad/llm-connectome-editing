import sys; sys.path.insert(0,"/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd, numpy as np
n=pd.read_feather('neurons.feather');e=pd.read_feather('edges.feather')
kc=n[n['class']=='Kenyon_Cell']
act=lambda o:kc['baseline_%s_hz'%o]>0
only=kc[act('A')&~act('B')&~act('C')&~act('D')]
av=n[n.type.isin(['MBON01','MBON03','MBON04','MBON05','MBON06'])].idx
ap=n[n.type.isin(['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'])].idx
def build(f_av,f_ap):
    s=e[e.pre.isin(only.idx)&e.post.isin(av)].copy(); s['w']=s.w*f_av
    t=e[e.pre.isin(only.idx)&e.post.isin(ap)].copy(); t['w']=t.w*f_ap
    return pd.concat([s,t])
if __name__=="__main__":
    d=build(float(sys.argv[1]),float(sys.argv[2]))
    print(len(d)); s,r=harness.forward(d); print(s)
