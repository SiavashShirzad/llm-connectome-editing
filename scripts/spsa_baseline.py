"""Conventional baseline: a gradient-free optimiser (sign-SPSA) driven by a scalar loss on the same four
training odors, with the same edit constraints and a fixed forward-pass budget."""

import sys, os, json, numpy as np, pandas as pd, harness, flysim, odors, warnings

warnings.filterwarnings("ignore")
out, budget = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
net = harness._n()
a = net.ann
rng = np.random.default_rng(0)
ro = net.idx(odors.APPROACH + odors.AVOID)
kc = np.flatnonzero(a["class"].eq("Kenyon_Cell").to_numpy())
m = np.isin(net.post, ro) & (np.isin(net.pre, kc) | np.isin(net.pre, ro)) & (net.w != 0)
pre, post, w0 = net.pre[m], net.post[m], net.w[m]
names = list(harness.ODOR_SEEDS)
OD = [odors.odor(net, harness.ODOR_SEEDS[k]) for k in names]
used = 0


def delta(u):
    return pd.DataFrame({"pre": pre, "post": post, "w": w0 * 10.0 ** np.clip(u, -1, 1)})


def loss(u):
    global used
    used += 1
    R = flysim.run(net, OD, delta=delta(u), t=1.0, seed=1000 + used)
    v, app, avo = odors.valence(net, R)
    return float(v[0] + 2.0 * np.abs(v[1:] - BASE[1:]).sum()), v


R0 = flysim.run(net, OD, t=1.0, seed=1000)
BASE = odors.valence(net, R0)[0]
u = np.zeros(len(w0))
best = (np.inf, u.copy())
c, lr = 0.3, 0.15
log = []
while used + 2 <= budget:
    d = rng.choice([-1.0, 1.0], len(u))
    lp, vp = loss(u + c * d)
    lm, vm = loss(u - c * d)
    for l, uu in ((lp, u + c * d), (lm, u - c * d)):
        if l < best[0]:
            best = (l, np.clip(uu, -1, 1).copy())
    if lp != lm:
        u = np.clip(u - lr * np.sign(lp - lm) * d, -1, 1)
    log.append(dict(used=used, loss_plus=lp, loss_minus=lm, best=best[0]))
    if len(log) % 10 == 0:
        print(log[-1], flush=True)
d = delta(best[1])
d = d[np.abs(d.w - w0) > 1e-6]
harness.validate(d).to_feather(f"{out}/edit.feather")
json.dump(log, open(f"{out}/log.json", "w"))
print(
    f"spsa budget {budget}: parameters {len(w0)}, forward passes {used}, best training loss {best[0]:.2f}, edits saved {len(d)}"
)
