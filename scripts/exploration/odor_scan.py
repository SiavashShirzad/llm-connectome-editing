# Scan candidate odors for the valence task.
# Run from the scripts folder: PYTHONPATH=. python exploration/odor_scan.py
import numpy as np, pandas as pd, flysim, odors, warnings

warnings.filterwarnings("ignore")
net = odors.mb_net()
a = net.ann
S = list(range(16))
R = flysim.run(net, [odors.odor(net, s) for s in S], t=1.0, seed=1)
R2 = flysim.run(net, [odors.odor(net, s) for s in S], t=1.0, seed=2)
v, app, avo = odors.valence(net, R)
v2, _, _ = odors.valence(net, R2)
kc = a["class"].eq("Kenyon_Cell").to_numpy()
print("seed  KC%   app_hz  avo_hz  index  index(seed2)")
for i, s in enumerate(S):
    print(f"{s:4d} {100*(R[i, kc] > 0).mean():5.1f} {app[i]:7.1f} {avo[i]:7.1f} {v[i]:6.2f} {v2[i]:6.2f}")
mb = a.type.str.startswith("MBON").to_numpy()
M = a[mb].assign(**{f"o{s}": R[i][mb] for i, s in enumerate(S)}).groupby("type")[[f"o{s}" for s in S]].mean()
print(M[(M > 1).any(axis=1)].round(0).astype(int).to_string())
