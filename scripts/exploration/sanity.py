# First sanity run of several stimuli.
# Run from the scripts folder: PYTHONPATH=. python exploration/sanity.py
import time, numpy as np, pandas as pd, flysim

net = flysim.Net()
a = net.ann
conds = {
    "none": {},
    "DNp01": {"DNp01": 150},
    "ORN_DM1": {"ORN_DM1": 150},
    "ORN_DA1": {"ORN_DA1": 150},
    "ORN_V": {"ORN_V": 150},
    "ORN_DM1@50": {"ORN_DM1": 50},
    "MDN": {"MDN": 150},
    "JO-EV1": {"JO-EV1": 150},
}
t0 = time.time()
R = flysim.run(net, list(conds.values()), t=1.0)
print(f"{len(conds)} conditions, 1 s each: {time.time()-t0:.1f} s wall")
kc = a["class"].eq("Kenyon_Cell").to_numpy()
mb = a.type.str.startswith("MBON").to_numpy()
pn = a.type.str.contains(r"_(?:ad|l|lv|v|il)\d?PN", regex=True).to_numpy()
sens = a.superclass.astype(str).str.contains("sensory").to_numpy()
print(
    f"{'cond':12s} {'active':>7s} {'max_hz':>7s} {'>100Hz':>7s} {'PN_act':>7s} {'KC_act%':>8s} {'KC_hz':>6s} {'MBON_act':>8s} {'APL_hz':>7s} {'DLMn':>6s} {'MN9':>5s}"
)
for (k, s), r in zip(conds.items(), R):
    ns = ~sens
    print(
        f"{k:12s} {(r > 0).sum():7d} {r[ns].max():7.0f} {(r[ns] > 100).sum():7d} {(r[pn] > 0).sum():7d} {100*(r[kc] > 0).mean():8.1f} {r[kc].mean():6.1f} {(r[mb] > 0).sum():8d} "
        f"{r[net.idx('APL')].mean():7.1f} {r[a.type.str.startswith('DLMn').to_numpy()].mean():6.1f} {r[net.idx('MN9')].mean():5.1f}"
    )
r = R[2]
m = a[mb].assign(rate=r[mb]).groupby("type").rate.mean().sort_values(ascending=False)
print("DM1 MBON rates:", m[m > 0].round(1).to_dict())
