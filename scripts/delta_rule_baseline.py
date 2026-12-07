"""Conventional supervised baseline: iterative error-driven (delta-rule) plasticity on Kenyon-cell -> MBON weights.
Each iteration is one forward pass on the four training odors; dw_ij ~ sum_odors (target_j - rate_j) * rate_i.
"""

import sys, os, json, numpy as np, pandas as pd, harness, flysim, odors, warnings

warnings.filterwarnings("ignore")
out, budget, checkpoints = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]]
net = harness._n()
a = net.ann
app, avo = net.idx(odors.APPROACH), net.idx(odors.AVOID)
ro = np.concatenate([app, avo])
kc = np.flatnonzero(a["class"].eq("Kenyon_Cell").to_numpy())
m = np.isin(net.post, ro) & np.isin(net.pre, kc) & (net.w > 0)
pre, post, w0 = net.pre[m], net.post[m], net.w[m]
names = list(harness.ODOR_SEEDS)
OD = [odors.odor(net, harness.ODOR_SEEDS[k]) for k in names]
AVOID_TARGET_HZ, ETA = 20.0, 0.5


def delta(g):
    return pd.DataFrame({"pre": pre, "post": post, "w": w0 * g})


def save(g, tag):
    d = delta(g)
    d = d[np.abs(d.w - w0) > 0.02 * w0]
    os.makedirs(f"{out}_{tag}", exist_ok=True)
    harness.validate(d).to_feather(f"{out}_{tag}/edit.feather")
    return len(d)


R0 = flysim.run(net, OD, t=1.0, seed=1000)
BASE = odors.valence(net, R0)[0]
target = R0.copy()
target[0, app] = 0.0
target[0, avo] = AVOID_TARGET_HZ  # odor A: no approach, avoidance on
g = np.ones(len(w0))
best = (np.inf, g.copy())
log = []
for it in range(1, budget + 1):
    R = flysim.run(net, OD, delta=delta(g), t=1.0, seed=1000 + it)
    v = odors.valence(net, R)[0]
    loss = float(v[0] + 2.0 * np.abs(v[1:] - BASE[1:]).sum())
    if loss < best[0]:
        best = (loss, g.copy())
    err = (target - R) / AVOID_TARGET_HZ  # (odor, neuron)
    E = sum(err[o, post] * R[o, pre] for o in range(len(OD)))  # delta rule: post error x pre rate
    if np.abs(E).max() > 0:
        g = np.clip(g + ETA * E / np.abs(E).max(), 0.0, harness.MAX_FACTOR)
    log.append(dict(it=it, loss=loss, index=[round(float(x), 2) for x in v]))
    if it % 10 == 0:
        print(log[-1], flush=True)
    if it in checkpoints:
        print(f"checkpoint {it}: best training loss {best[0]:.2f}, edits {save(best[1], it)}", flush=True)
json.dump(log, open(f"{out}_log.json", "w"))
