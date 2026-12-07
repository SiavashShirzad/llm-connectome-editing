"""Mechanism, dose-response, robustness and control analyses for the repair task. Writes runs/repair/analysis.json."""

import sys, json, numpy as np, pandas as pd, harness_repair as H, flysim, warnings

warnings.filterwarnings("ignore")
net = H._n()
a = net.ann
N = net.N
ty = a.type.to_numpy()
cls = np.where(a["class"].isna(), a.superclass.astype(str), a["class"].astype(str))
alln = cls == "ALLN"
exc_ln = np.flatnonzero(alln & (a.sign.to_numpy() > 0))
pn = H.pn_mask()
HELD = ["VA2", "DM4", "VM2", "DA2", "DL1", "VA1d", "DM2", "VC1"]
edits = {p.split("/")[-2]: H.validate(pd.read_feather(p)) for p in sys.argv[1:]}
out = {"n_exc_ln": int(len(exc_ln)), "n_alln": int(alln.sum())}
bk = net.post.astype(np.int64) * N + net.pre
order = np.argsort(bk)


def w0_of(d):
    return net.w[order][np.searchsorted(bk[order], d.post.to_numpy() * N + d.pre.to_numpy())]


def sim(delta, wscale=1.0, seed=8000):
    R = flysim.run(net, [{f"ORN_{g}": 150} for g in HELD], delta=delta, t=1.0, seed=seed, wscale=wscale)
    s = H.odor_scores(R, HELD)
    s["exc_ln_over_150hz"] = float((R[:, exc_ln] > 150).sum(1).mean())
    return s


# 1. mechanism: time course for one held-out odor, unedited vs each edit; recurrent gain of excitatory LN block
cog = H.cognate("VA2")
other_pn = np.setdiff1d(np.flatnonzero(pn), cog)
rec = {"exc_ln": exc_ln, "own_pn": cog, "other_pn": other_pn}
out["timecourse"] = {}
for k, d in [("unedited", None)] + list(edits.items()):
    _, tr = flysim.run(net, [{"ORN_VA2": 150}], delta=d, t=0.5, seed=8000, record=rec, bin_ms=5.0)
    out["timecourse"][k] = {q: tr[q][0].round(2).tolist() for q in rec}


def ln_gain(delta):
    pre, post, w = net.edges(delta)
    m = np.isin(pre, exc_ln) & np.isin(post, exc_ln)
    ix = {n: i for i, n in enumerate(exc_ln)}
    M = np.zeros((len(exc_ln), len(exc_ln)))
    M[[ix[q] for q in post[m]], [ix[p] for p in pre[m]]] = w[m] * flysim.WSYN
    return float(np.abs(np.linalg.eigvals(M)).max())


out["exc_ln_recurrent_gain_mV"] = {k: ln_gain(d) for k, d in [("unedited", None)] + list(edits.items())}
print("gain", out["exc_ln_recurrent_gain_mV"], flush=True)

# 2. dose-response on each edit: apply a fraction f of the weight change
out["dose"] = {}
for k, d in edits.items():
    w0 = w0_of(d)
    out["dose"][k] = {}
    for f in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        dd = d.assign(w=(w0 + f * (d.w.to_numpy() - w0)).astype(np.float32))
        out["dose"][k][str(f)] = sim(dd)["pn_similarity"]
    print("dose", k, out["dose"][k], flush=True)

# 3. cumulative by presynaptic type (largest first) for each edit
out["by_type"] = {}
for k, d in edits.items():
    order_t = pd.Series(ty[d.pre]).value_counts()
    res = []
    for n in (1, 2, 3, 4, 6, 9, len(order_t)):
        if n > len(order_t):
            continue
        sub = d[np.isin(ty[d.pre], order_t.index[:n])]
        res.append(dict(n_types=int(n), n_edits=int(len(sub)), pn_similarity=sim(sub)["pn_similarity"]))
    out["by_type"][k] = res
    print("by_type", k, res, flush=True)

# 4. robustness to global synaptic weight scale
out["wscale"] = {}
for ws in (0.8, 1.0, 1.2):
    out["wscale"][str(ws)] = {k: sim(d, wscale=ws) for k, d in [("unedited", None)] + list(edits.items())}
    print(
        "wscale", ws, {k: round(v["pn_similarity"], 2) for k, v in out["wscale"][str(ws)].items()}, flush=True
    )

# 5. controls with a non-ignited reference: 8 seeds x 4 non-olfactory stimuli
CTRL = {
    "giant_fibre": {"DNp01": 150},
    "backward_walk": {"MDN": 150},
    "antennal_mechano": {("JO-EV1", "JO-EV2", "JO-EV3"): 150},
    "looming": {"LPLC2": 150},
}
seeds = list(range(9000, 9008))
ref = [flysim.run(net, list(CTRL.values()), t=1.0, seed=s) for s in seeds]
ign = np.array([[(r[i, exc_ln] > 150).sum() > 20 for i in range(len(CTRL))] for r in ref])
out["controls"] = {
    "ignited_reference_runs": {c: int(ign[:, i].sum()) for i, c in enumerate(CTRL)},
    "n_seeds": len(seeds),
    "edits": {},
}
for k, d in edits.items():
    ed = [flysim.run(net, list(CTRL.values()), delta=d, t=1.0, seed=s) for s in seeds]
    cc = np.array([[np.corrcoef(e[i], r[i])[0, 1] for i in range(len(CTRL))] for e, r in zip(ed, ref)])
    eign = np.array([[(e[i, exc_ln] > 150).sum() > 20 for i in range(len(CTRL))] for e in ed])
    out["controls"]["edits"][k] = {
        c: dict(
            min_similarity_all=float(cc[:, i].min()),
            min_similarity_nonignited_ref=float(cc[~ign[:, i], i].min()) if (~ign[:, i]).any() else None,
            ignited_after_edit=int(eign[:, i].sum()),
        )
        for i, c in enumerate(CTRL)
    }
    print("controls", k, out["controls"]["edits"][k]["antennal_mechano"], flush=True)
print("ignited reference", out["controls"]["ignited_reference_runs"])
json.dump(out, open("/hdd1/NeuroPlastic/runs/repair/analysis.json", "w"))
