"""Emit LaTeX table bodies from the result tables so that numbers in the manuscript tables are generated, not typed."""

import json, numpy as np, pandas as pd

T, P = "/hdd1/NeuroPlastic/paper/tables", "/hdd1/NeuroPlastic/paper"
yn = lambda b: "yes" if b else "no"


def m(x, d=2, sign=False):
    """Number in math mode (proper minus sign); values that round to zero lose the sign."""
    x = 0.0 if abs(x) < 0.5 * 10**-d else x
    return f"${x:+.{d}f}$" if sign else f"${x:.{d}f}$"

r = pd.read_csv(f"{T}/repair.csv")
a = json.load(open("/hdd1/NeuroPlastic/runs/repair/analysis.json"))
names = {f"r{i}": f"L{i}" for i in range(1, 6)} | {f"anon{i}": f"U{i}" for i in range(1, 4)}
rows = []
for _, x in r[r.kind == "llm"].iterrows():
    k = x.run
    g = a["exc_ln_recurrent_gain_mV"][k]
    rc = r[(r.kind == "random") & (r.run == k)].iloc[0]
    c = a["controls"]["edits"][k]
    mn = min(v["min_similarity_nonignited_ref"] for v in c.values())
    rows.append(
        f"{names[k]} & {x['labels']} & {int(x.passes_used)} & {int(x.n_edits):,} ({100*x.n_edits/5920440:.2f}) & {m(x.pn_similarity)} & {x.other_pn_hz:.1f} & {x.own_min_hz:.0f} & {g:.0f} & {'extinguish' if g < 200 else 'decouple'} & {mn:.3f} & {rc.pn_similarity:.2f} \\\\"
    )
u = r[r.kind == "unedited"].iloc[0]
cr = r[r.kind == "crude"].iloc[0]
rows.insert(
    0,
    f"Unedited & -- & -- & 0 & {u.pn_similarity:.2f} & {u.other_pn_hz:.1f} & {u.own_min_hz:.0f} & {a['exc_ln_recurrent_gain_mV']['unedited']:.0f} & -- & -- & -- \\\\ \\midrule",
)
rows.append(
    f"\\midrule Reference$^a$ & -- & -- & {int(cr.n_edits):,} ({100*cr.n_edits/5920440:.2f}) & {m(cr.pn_similarity)} & {cr.other_pn_hz:.1f} & {cr.own_min_hz:.0f} & -- & -- & -- & -- \\\\"
)
open(f"{P}/tab_repair.tex", "w").write(("\n".join(rows) + "\n\\bottomrule\n").replace("-0.00 ", "0.00 "))

v = pd.read_csv(f"{T}/valence.csv")
rows = []
order = ["0 passes", "10 passes", "50 passes", "anonymous, 50 passes", "multi-intensity, 20 passes"]
lab = {
    "0 passes": "0",
    "10 passes": "10",
    "50 passes": "50",
    "anonymous, 50 passes": "50, no labels",
    "multi-intensity, 20 passes": "20, three strengths per test",
}
for c in order:
    l = v[(v.condition == c) & (v.kind == "llm")]
    rr = v[(v.condition == c) & (v.kind == "random")]
    rows.append(
        f"{lab[c]} & {len(l)} & {int(l.passes_used.min())}--{int(l.passes_used.max())} & {int(l.n_edits.min())}--{int(l.n_edits.max())} & {m(l.A.min(), sign=True)} to {m(l.A.max(), sign=True)} & {int(l.flip.sum())}/{len(l)} & {int(l.both.sum())}/{len(l)} & {l.max_novel_shift.min():.2f}--{l.max_novel_shift.max():.2f} & {int(rr.flip.sum())}/{len(rr)} \\\\"
    )
rows.append("\\midrule")
for k, nm in [
    ("biology", "One-step weakening rule"),
    ("spsa_50", "SPSA optimiser, 50 tests"),
    ("spsa_300", "SPSA optimiser, 300 tests"),
    ("delta_20", "Delta learning rule, 20 tests"),
    ("delta_50", "Delta learning rule, 50 tests"),
]:
    x = v[v.name.str.startswith(k)].iloc[0]
    rows.append(
        f"{nm} & 1 & {'--' if k == 'biology' else k.split('_')[1]} & {int(x.n_edits):,} & {m(x.A, sign=True)} & {int(x.flip)}/1 & {int(x.both)}/1 & {x.max_novel_shift:.2f} & -- \\\\"
    )
open(f"{P}/tab_valence.tex", "w").write(("\n".join(rows) + "\n\\bottomrule\n").replace("-0.00 ", "0.00 "))

short = {"0 passes": "T0", "10 passes": "T10", "50 passes": "T50", "anonymous, 50 passes": "U50", "multi-intensity, 20 passes": "M20"}
agent = {}
for c in order:
    for i, r_ in enumerate(sorted(v[(v.condition == c) & (v.kind == "llm")].run), 1):
        agent[r_] = f"{short[c]}-{i}"
rows = []
for _, x in v[v.kind.isin(["llm", "random"])].sort_values(["condition", "run", "kind"]).iterrows():
    rows.append(
        f"{agent[x.run]} & {'agent' if x.kind == 'llm' else 'random'} & {'' if np.isnan(x.passes_used) else int(x.passes_used)} & {int(x.n_edits)} & {m(x.A, sign=True)} & {m(x.A_worst, sign=True)} & {m(x.B, sign=True)} & {m(x.C, sign=True)} & {m(x.D, sign=True)} & {m(x.E, sign=True)} & {m(x.F, sign=True)} & {yn(x.flip)} & {yn(x.preserve)} \\\\"
    )
open(f"{P}/tab_valence_all.tex", "w").write(("\n".join(rows) + "\n\\bottomrule\n").replace("-0.00 ", "0.00 "))

rd = pd.read_csv(f"{T}/reading.csv")
lv = {"L2": "cell-type names", "L1": "class and transmitter", "L0": "anonymous", "Lperm": "shuffled control"}
rows = [
    f"{'pilot' if x.experiment == 'read_pilot' else 'main'} & {lv[x.level]} & {x.correct}/{x.n} & {x.mean_conf:.2f} \\\\"
    for _, x in rd.iterrows()
]
open(f"{P}/tab_reading.tex", "w").write(("\n".join(rows) + "\n\\bottomrule\n").replace("-0.00 ", "0.00 "))

rows = []
for k, c in a["controls"]["edits"].items():
    w = a["wscale"]
    d = a["dose"][k]
    rows.append(
        f"{names[k]} & {m(w['0.8'][k]['pn_similarity'])} & {m(w['1.0'][k]['pn_similarity'])} & {m(w['1.2'][k]['pn_similarity'])} & {w['1.0'][k]['exc_ln_over_150hz']:.0f} & {m(d['0.75'])} & {m(d['0.9'])} & "
        + " & ".join(
            f"{c[q]['min_similarity_all']:.2f}/{c[q]['min_similarity_nonignited_ref']:.3f}/{c[q]['ignited_after_edit']}"
            for q in ("giant_fibre", "antennal_mechano")
        )
        + " \\\\"
    )
open(f"{P}/tab_repair_extra.tex", "w").write(
    ("\n".join(rows) + "\n\\bottomrule\n").replace("-0.00 ", "0.00 ")
)
print(open(f"{P}/tab_repair.tex").read())
print(open(f"{P}/tab_valence.tex").read())
