# Find which neurons fire at high rate for every odor.
# Run from the scripts folder: PYTHONPATH=. python exploration/diag.py
import numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
net = flysim.Net()
a = net.ann
o0 = {("DM1_lPN",): 120, ("DA1_lPN",): 120, ("VA2_adPN",): 40}
o1 = {("DL5_adPN",): 120, ("VM2_adPN",): 120, ("DM4_adPN",): 40}
for o in (o0, o1):
    for k in o:
        assert len(net.idx(k)), k
R = flysim.run(net, [o0, o1], t=1.0, wscale=0.6)
kc = a["class"].eq("Kenyon_Cell").to_numpy()
for r in R:
    x = a.assign(rate=r)
    h = x[x.rate > 150]
    print(
        "n>150:",
        len(h),
        h.groupby("type")
        .agg(
            n=("rate", "size"), hz=("rate", "mean"), nt=("consensus_nt", "first"), sc=("superclass", "first")
        )
        .sort_values("hz", ascending=False)
        .head(14)
        .to_string(),
    )
    k = x[kc & (x.rate > 0)]
    print(
        "active KCs by type:",
        k.type.value_counts().to_dict(),
        "top KC Hz",
        k.rate.nlargest(5).round(0).tolist(),
    )
both = (R[0] > 150) & (R[1] > 150)
print("shared >150:", both.sum())
# self/reciprocal excitation among the shared set
i = np.flatnonzero(both)
m = np.isin(net.pre, i) & np.isin(net.post, i)
e = pd.DataFrame(
    {"pre": a.type.to_numpy()[net.pre[m]], "post": a.type.to_numpy()[net.post[m]], "w": net.w[m]}
)
print(
    "edges within shared set:",
    len(e),
    "autapses:",
    int((net.pre[m] == net.post[m]).sum()),
    "sum exc w",
    e.w[e.w > 0].sum(),
    "sum inh w",
    e.w[e.w < 0].sum(),
)
print(e.groupby(["pre", "post"]).w.sum().sort_values(ascending=False).head(12).to_string())
# input to the shared set from the forced PNs
