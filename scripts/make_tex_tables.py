"""Emit LaTeX table bodies from the result tables so that numbers in the manuscript tables are generated, not typed."""

import json, numpy as np, pandas as pd

T, P = "/hdd1/NeuroPlastic/paper/tables", "/hdd1/NeuroPlastic/paper"
yn = lambda b: "yes" if b else "no"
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
        f"{names[k]} & {x['labels']} & {int(x.passes_used)} & {int(x.n_edits):,} ({100*x.n_edits/5920440:.2f}) & {x.pn_similarity:.2f} & {x.other_pn_hz:.1f} & {x.own_min_hz:.0f} & {g:.0f} & {'extinguish' if g < 200 else 'decouple'} & {mn:.3f} & {rc.pn_similarity:.2f} \\\\"
    )
u = r[r.kind == "unedited"].iloc[0]
cr = r[r.kind == "crude"].iloc[0]
rows.insert(
    0,
    f"Unedited & -- & -- & 0 & {u.pn_similarity:.2f} & {u.other_pn_hz:.1f} & {u.own_min_hz:.0f} & {a['exc_ln_recurrent_gain_mV']['unedited']:.0f} & -- & -- & -- \\\\ \\midrule",
)
rows.append(
    f"\\midrule Reference$^a$ & -- & -- & {int(cr.n_edits):,} ({100*cr.n_edits/5920440:.2f}) & {cr.pn_similarity:.2f} & {cr.other_pn_hz:.1f} & {cr.own_min_hz:.0f} & -- & -- & -- & -- \\\\"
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
    "multi-intensity, 20 passes": "20, multi-intensity",
}
for c in order:
    l = v[(v.condition == c) & (v.kind == "llm")]
    rr = v[(v.condition == c) & (v.kind == "random")]
    rows.append(
        f"{lab[c]} & {len(l)} & {int(l.passes_used.min())}--{int(l.passes_used.max())} & {int(l.n_edits.min())}--{int(l.n_edits.max())} & {l.A.min():+.2f} to {l.A.max():+.2f} & {int(l.flip.sum())}/{len(l)} & {int(l.both.sum())}/{len(l)} & {l.max_novel_shift.min():.2f}--{l.max_novel_shift.max():.2f} & {int(rr.flip.sum())}/{len(rr)} \\\\"
    )
rows.append("\\midrule")
for k, nm in [
    ("biology", "One-shot depression rule"),
    ("spsa_50", "SPSA, 50 passes"),
    ("spsa_300", "SPSA, 300 passes"),
    ("delta_20", "Delta rule, 20 passes"),
    ("delta_50", "Delta rule, 50 passes"),
]:
    x = v[v.name.str.startswith(k)].iloc[0]
    rows.append(
        f"{nm} & 1 & {'--' if k == 'biology' else k.split('_')[1]} & {int(x.n_edits):,} & {x.A:+.2f} & {int(x.flip)}/1 & {int(x.both)}/1 & {x.max_novel_shift:.2f} & -- \\\\"
    )
open(f"{P}/tab_valence.tex", "w").write(("\n".join(rows) + "\n\\bottomrule\n").replace("-0.00 ", "0.00 "))

rows = []
for _, x in v[v.kind.isin(["llm", "random"])].sort_values(["condition", "run", "kind"]).iterrows():
    rows.append(
        f"{x.run.replace('_', chr(92)+'_')} & {x.kind} & {'' if np.isnan(x.passes_used) else int(x.passes_used)} & {int(x.n_edits)} & {x.A:+.2f} & {x.A_worst:+.2f} & {x.B:+.2f} & {x.C:+.2f} & {x.D:+.2f} & {x.E:+.2f} & {x.F:+.2f} & {yn(x.flip)} & {yn(x.preserve)} \\\\"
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
        f"{names[k]} & {w['0.8'][k]['pn_similarity']:.2f} & {w['1.0'][k]['pn_similarity']:.2f} & {w['1.2'][k]['pn_similarity']:.2f} & {w['1.0'][k]['exc_ln_over_150hz']:.0f} & {d['0.75']:.2f} & {d['0.9']:.2f} & "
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
