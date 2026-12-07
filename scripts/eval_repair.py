"""Held-out evaluation of repair edits: unseen odors, two intensities, new seeds, extra non-olfactory controls."""

import sys, numpy as np, pandas as pd, harness_repair as H, flysim, warnings

warnings.filterwarnings("ignore")
net = H._n()
a = net.ann
N = net.N
HELD = [
    g
    for g in ["VA2", "DM4", "VM2", "DA2", "DL1", "VA1d", "DM2", "VC1"]
    if len(net.idx(f"ORN_{g}")) and len(H.cognate(g))
]
CTRL = {
    "giant_fibre": {"DNp01": 150},
    "backward_walk": {"MDN": 150},
    "antennal_mechano": {("JO-EV1", "JO-EV2", "JO-EV3"): 150},
    "looming": {"LPLC2": 150},
}
RUNS = [(150.0, 7000), (150.0, 7001), (100.0, 7002), (100.0, 7003)]
cls = np.where(a["class"].isna(), a.superclass.astype(str), a["class"].astype(str))


def evaluate(delta):
    return [H._run(delta, HELD, seed=s, rate=r, controls=CTRL) for r, s in RUNS]


def report(name, ev, base, d=None):
    S = [H.odor_scores(R[: len(HELD)], HELD) for R in ev]
    sim = np.mean([s["pn_similarity"] for s in S])
    own = np.min([s["own_channel_hz"] for s in S])
    oth = np.mean([s["other_channels_hz"] for s in S])
    hot = np.mean([s["neurons_over_150hz"] for s in S])
    cc = {
        k: np.min([np.corrcoef(R[len(HELD) + i], B[len(HELD) + i])[0, 1] for R, B in zip(ev, base)])
        for i, k in enumerate(CTRL)
    }
    ok = (sim <= 0.20, own >= 20, min(cc.values()) >= 0.95)
    print(
        f"\n### {name}: n_edits {0 if d is None else len(d)} ({0 if d is None else 100*len(d)/len(net.w):.4f}% of connections)"
    )
    print(
        f"  unseen odors ({len(HELD)}): PN similarity {sim:.2f} | weakest own-channel {own:.0f} Hz | other PNs {oth:.1f} Hz | neurons >150 Hz {hot:.0f}"
    )
    print(
        "  control similarity to unedited (min over runs): "
        + ", ".join(f"{k} {v:.3f}" for k, v in cc.items())
    )
    print(
        f"  odor-specific: {'PASS' if ok[0] else 'FAIL'} | own channel kept: {'PASS' if ok[1] else 'FAIL'} | other behaviours kept: {'PASS' if ok[2] else 'FAIL'}"
    )
    if d is not None and len(d):
        g = pd.DataFrame({"pre": cls[d.pre], "post": cls[d.post]}).value_counts().head(5)
        print("  edits by class (pre -> post): " + "; ".join(f"{p}->{q} {n}" for (p, q), n in g.items()))
        print(
            "  edits by pre type: "
            + "; ".join(
                f"{k} {v}" for k, v in pd.Series(a.type.to_numpy()[d.pre]).value_counts().head(6).items()
            )
        )


def random_control(d, rng):
    bk = net.post.astype(np.int64) * N + net.pre
    o = np.argsort(bk)
    pos = o[np.searchsorted(bk[o], d.post.to_numpy() * N + d.pre.to_numpy())]
    fac = d.w.to_numpy() / net.w[pos]
    out = []
    for c, ii in pd.Series(np.arange(len(d))).groupby(cls[d.pre]):
        pool = np.flatnonzero(
            (cls[net.pre] == c) & (np.sign(net.w) == np.sign(np.median(net.w[pos[ii.to_numpy()]])))
        )
        pick = rng.choice(pool, min(len(ii), len(pool)), replace=False)
        out.append(
            pd.DataFrame(
                {
                    "pre": net.pre[pick],
                    "post": net.post[pick],
                    "w": net.w[pick] * fac[ii.to_numpy()][: len(pick)],
                }
            )
        )
    return pd.concat(out, ignore_index=True)


print("held-out odors:", HELD)
base = evaluate(None)
report("unedited", base, base)
m = (cls[net.pre] == "ALLN") & (net.w > 0)
crude = pd.DataFrame({"pre": net.pre[m], "post": net.post[m], "w": np.zeros(m.sum(), np.float32)})
report("crude reference (silence all excitatory local-neuron outputs)", evaluate(crude), base, crude)
for p in sys.argv[1:]:
    d = H.validate(pd.read_feather(p))
    report(p.split("/")[-2], evaluate(d), base, d)
    rc = H.validate(random_control(d, np.random.default_rng(0)))
    report(
        p.split("/")[-2] + " random control (same count and factors, same presynaptic class)",
        evaluate(rc),
        base,
        rc,
    )
