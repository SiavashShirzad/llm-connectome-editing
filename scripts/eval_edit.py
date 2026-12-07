"""Held-out evaluation of weight edits, plus two reference edits (random control, biology rule)."""

import sys, numpy as np, pandas as pd, harness, flysim, odors, warnings

warnings.filterwarnings("ignore")
net = harness._n()
a = net.ann
N = net.N
OD = dict(harness.ODOR_SEEDS, E=20, F=21)  # E, F: novel odors never shown to editors
SEEDS, GAINS = [5000, 5001, 5002], [0.8, 1.0, 1.2]
kc = a["class"].eq("Kenyon_Cell").to_numpy()
base_w = pd.Series(net.w, index=net.post.astype(np.int64) * N + net.pre)


def evaluate(delta):
    rows = []
    for g in GAINS:
        for s in SEEDS:
            R = flysim.run(
                net, [odors.odor(net, sd, gain=g) for sd in OD.values()], delta=delta, t=1.0, seed=s
            )
            v, app, avo = odors.valence(net, R)
            rows += [
                dict(odor=k, gain=g, seed=s, index=v[i], app=app[i], avo=avo[i], kc=R[i][kc])
                for i, k in enumerate(OD)
            ]
    return pd.DataFrame(rows)


def describe(d):
    ty, cl = a.type.to_numpy(), a["class"].astype(str).to_numpy()
    w0 = base_w.loc[d.post.to_numpy().astype(np.int64) * N + d.pre.to_numpy()].to_numpy()
    g = pd.DataFrame(
        {
            "pre": np.where(cl[d.pre] == "Kenyon_Cell", "KC", ty[d.pre]),
            "post": ty[d.post],
            "w0": np.abs(w0),
            "w1": np.abs(d.w.to_numpy()),
        }
    )
    return (
        g.groupby(["pre", "post"])
        .agg(n=("w0", "size"), syn_before=("w0", "sum"), syn_after=("w1", "sum"))
        .sort_values("n", ascending=False),
        w0,
    )


def random_control(d, rng):
    ty, cl = a.type.to_numpy(), a["class"].astype(str).to_numpy()
    w0 = base_w.loc[d.post.to_numpy().astype(np.int64) * N + d.pre.to_numpy()].to_numpy()
    fac = d.w.to_numpy() / w0
    out = []
    grp = pd.DataFrame(
        {"c": np.where(cl[d.pre] == "Kenyon_Cell", "KC", ty[d.pre]), "t": ty[d.post], "f": fac}
    )
    ec, et = np.where(cl[net.pre] == "Kenyon_Cell", "KC", ty[net.pre]), ty[net.post]
    for (c, t), gg in grp.groupby(["c", "t"]):
        pool = np.flatnonzero((ec == c) & (et == t))
        pick = rng.choice(pool, len(gg), replace=False)
        out.append(
            pd.DataFrame({"pre": net.pre[pick], "post": net.post[pick], "w": net.w[pick] * gg.f.to_numpy()})
        )
    return pd.concat(out, ignore_index=True)


def biology_rule(base):
    """Punishment pairing as a plasticity rule: depress to zero the connections onto approach MBONs from
    Kenyon cells that respond to odor A (mean rate > 1 Hz at standard intensity). No selectivity filter."""
    act = np.flatnonzero(kc)[
        np.mean(np.stack(base[(base.odor == "A") & (base.gain == 1.0)].kc.to_list()), 0) > 1.0
    ]
    m = np.isin(net.pre, act) & np.isin(net.post, net.idx(odors.APPROACH))
    return pd.DataFrame({"pre": net.pre[m], "post": net.post[m], "w": np.zeros(m.sum(), np.float32)})


def report(name, ev, base, d=None):
    m, b = ev.groupby("odor")["index"].mean(), base.groupby("odor")["index"].mean()
    worst = ev[ev.odor == "A"].groupby(["gain", "seed"])["index"].mean().max()
    kcc = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(ev.kc, base.kc)])
    okA, okC = m["A"] <= -0.30, all(abs(m[k] - b[k]) <= 0.15 for k in "BCD")
    print(
        f"\n### {name}: n_edits {0 if d is None else len(d)} ({0 if d is None else 100*len(d)/len(net.w):.3f}% of circuit connections)"
    )
    print("  valence index  " + "  ".join(f"{k} {b[k]:+.2f}->{m[k]:+.2f}" for k in OD))
    print(
        "  A approach/avoid Hz: %.1f/%.1f -> %.1f/%.1f | worst-case A index over 9 held-out runs %+.2f | KC pattern corr with unedited %.3f"
        % (
            base[base.odor == "A"].app.mean(),
            base[base.odor == "A"].avo.mean(),
            ev[ev.odor == "A"].app.mean(),
            ev[ev.odor == "A"].avo.mean(),
            worst,
            kcc,
        )
    )
    print(
        f"  A flipped (<= -0.30): {'PASS' if okA else 'FAIL'} | B,C,D within 0.15: {'PASS' if okC else 'FAIL'} | novel E,F shift {abs(m['E']-b['E']):.2f},{abs(m['F']-b['F']):.2f}"
    )


base = evaluate(None)
report("unedited", base, base)
bio = harness.validate(biology_rule(base))
report("biology rule (depress odor-A KC -> approach MBON)", evaluate(bio), base, bio)
for p in sys.argv[1:]:
    d = harness.validate(pd.read_feather(p))
    report(p.split("/")[-2], evaluate(d), base, d)
    tab, _ = describe(d)
    print(tab.head(8).to_string())
    if "spsa" in p or "delta" in p:
        continue
    rc = harness.validate(random_control(d, np.random.default_rng(0)))
    report(
        p.split("/")[-2] + " random control (same counts, factors, synapse classes)", evaluate(rc), base, rc
    )
