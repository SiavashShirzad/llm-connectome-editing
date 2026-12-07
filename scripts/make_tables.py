"""Collect every evaluation result into tidy tables used by the figures and the manuscript."""

import re, json, glob, os, numpy as np, pandas as pd
from scipy.stats import binomtest

R, OUT = "/hdd1/NeuroPlastic/runs", "/hdd1/NeuroPlastic/paper/tables"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)


def fwd(path):
    try:
        return json.load(open(path))["used"]
    except Exception:
        return np.nan


def parse_valence(f, folder):
    rows, cur = [], None
    for ln in open(f):
        m = re.match(r"### (.+?): n_edits (\d+)", ln)
        if m:
            cur = dict(name=m.group(1), n_edits=int(m.group(2)), file=os.path.basename(f), folder=folder)
            rows.append(cur)
            continue
        if cur is None:
            continue
        if "valence index" in ln:
            for od, b, a in re.findall(r"([A-F]) ([+-][\d.]+)->([+-][\d.]+)", ln):
                cur[f"{od}_base"], cur[f"{od}"] = float(b), float(a)
        m = re.search(r"-> ([\d.]+)/([\d.]+) \| worst-case A index over 9 held-out runs ([+-][\d.]+)", ln)
        if m:
            cur["A_app_hz"], cur["A_avo_hz"], cur["A_worst"] = (
                float(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
            )
    return rows


val = []
for f, folder in [
    ("write_v2/eval_heldout.txt", "write_v2"),
    ("write_v2/eval_heldout_repeats.txt", "write_v2"),
    ("write_v2/eval_heldout_b50r2.txt", "write_v2"),
    ("write_v3/eval_heldout.txt", "write_v3"),
    ("write_v3/eval_heldout_2.txt", "write_v3"),
    ("write_v2/eval_baselines.txt", "write_v2"),
]:
    if os.path.exists(f"{R}/{f}"):
        val += parse_valence(f"{R}/{f}", folder)
v = pd.DataFrame(val).drop_duplicates(subset=["name"], keep="first")


def kind(n):
    if n == "unedited":
        return "unedited"
    if "random control" in n:
        return "random"
    if n.startswith("biology"):
        return "plasticity_rule"
    if n.startswith("spsa"):
        return "spsa"
    if n.startswith("delta"):
        return "delta_rule"
    return "llm"


def cond(n):
    b = n.split(" random")[0]
    if b.startswith("anon"):
        return "anonymous, 50 passes"
    if b.startswith("robust"):
        return "multi-intensity, 20 passes"
    m = re.match(r"budget_(\d+)", b)
    return f"{m.group(1)} passes" if m else b


v["kind"], v["condition"], v["run"] = v.name.map(kind), v.name.map(cond), v.name.str.split(" random").str[0]
v["passes_used"] = [
    fwd(f"{R}/{fo}/{ru}/forward_calls.json") if k == "llm" else np.nan
    for fo, ru, k in zip(v.folder, v.run, v.kind)
]
v.loc[(v.kind == "llm") & v.condition.eq("0 passes"), "passes_used"] = 0
v["max_bcd_shift"] = v[["B", "C", "D"]].sub(v[["B_base", "C_base", "D_base"]].to_numpy()).abs().max(1)
v["max_novel_shift"] = v[["E", "F"]].sub(v[["E_base", "F_base"]].to_numpy()).abs().max(1)
v["flip"], v["preserve"] = v.A <= -0.30, v.max_bcd_shift <= 0.15
v["both"] = v.flip & v.preserve
v.to_csv(f"{OUT}/valence.csv", index=False)
print("== VALENCE: every run")
print(
    v[
        [
            "run",
            "kind",
            "condition",
            "n_edits",
            "passes_used",
            "A",
            "A_worst",
            "max_bcd_shift",
            "max_novel_shift",
            "flip",
            "preserve",
            "both",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
g = (
    v[v.kind.isin(["llm", "random"])]
    .groupby(["condition", "kind"])
    .agg(
        n=("flip", "size"),
        flipped=("flip", "sum"),
        both=("both", "sum"),
        A_mean=("A", "mean"),
        A_min=("A", "min"),
        A_max=("A", "max"),
        edits_median=("n_edits", "median"),
    )
    .round(2)
)
print("\n== VALENCE: summary")
print(g.to_string())
g.to_csv(f"{OUT}/valence_summary.csv")


def parse_repair(f):
    rows, cur = [], None
    for ln in open(f):
        m = re.match(r"### (.+?): n_edits (\d+)", ln)
        if m:
            cur = dict(name=m.group(1), n_edits=int(m.group(2)))
            rows.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(
            r"PN similarity ([+-]?[\d.]+) \| weakest own-channel (\d+) Hz \| other PNs ([\d.]+) Hz \| neurons >150 Hz (\d+)",
            ln,
        )
        if m:
            cur.update(
                pn_similarity=float(m.group(1)),
                own_min_hz=float(m.group(2)),
                other_pn_hz=float(m.group(3)),
                over150=float(m.group(4)),
            )
        if "control similarity" in ln:
            for k, x in re.findall(r"(\w+) ([\d.]+)(?:,|$)", ln.split(":")[1].strip()):
                cur[f"ctrl_{k}"] = float(x)
        if "edits by pre type" in ln:
            cur["pre_types"] = ln.split(":")[1].strip()[:90]
    return rows


rep = []
for f in ("repair/eval_heldout.txt", "repair/eval_heldout_2.txt"):
    if os.path.exists(f"{R}/{f}"):
        rep += parse_repair(f"{R}/{f}")
if rep:
    r = pd.DataFrame(rep).drop_duplicates(subset=["name"], keep="first")
    r["kind"] = [
        (
            "unedited"
            if n == "unedited"
            else "crude" if n.startswith("crude") else "random" if "random" in n else "llm"
        )
        for n in r.name
    ]
    r["run"] = r.name.str.split(" random").str[0]
    r["labels"] = np.where(r.run.str.startswith("anon"), "anonymous", "labelled")
    r["passes_used"] = [
        fwd(f"{R}/repair/{ru}/forward_calls.json") if k == "llm" else np.nan for ru, k in zip(r.run, r.kind)
    ]
    r["specific"], r["own_kept"] = r.pn_similarity <= 0.20, r.own_min_hz >= 20
    r.to_csv(f"{OUT}/repair.csv", index=False)
    print("\n== REPAIR: every run")
    print(
        r[
            [
                "run",
                "kind",
                "labels",
                "n_edits",
                "passes_used",
                "pn_similarity",
                "own_min_hz",
                "other_pn_hz",
                "over150",
                "ctrl_giant_fibre",
                "ctrl_backward_walk",
                "ctrl_antennal_mechano",
                "ctrl_looming",
                "specific",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

rd = []
for run, n in (("read_pilot", 8), ("read_full", 16)):
    key = json.load(open(f"{R}/{run}/KEY_revealed.json"))
    truth = key["truth"]
    for level in ("L2", "L1", "L0", "Lperm"):
        for d in sorted(glob.glob(f"{R}/{run}/{key.get('folders', {}).get(level, level)}*")):
            if not os.path.exists(f"{d}/answers.json"):
                continue
            ans = sorted(json.load(open(f"{d}/answers.json")), key=lambda x: x["trial"])
            k = sum(a["choice"] == t for a, t in zip(ans, truth))
            rd.append(
                dict(
                    experiment=run,
                    level=level,
                    reader=os.path.basename(d),
                    correct=k,
                    n=len(truth),
                    mean_conf=np.mean([a["confidence"] for a in ans]),
                )
            )
rd = pd.DataFrame(rd)
rd.to_csv(f"{OUT}/reading.csv", index=False)
print("\n== READING")
print(rd.round(2).to_string(index=False))
for (e, l), gg in rd.groupby(["experiment", "level"]):
    k, n = int(gg.correct.sum()), int(gg.n.sum())
    ci = binomtest(k, n, 1 / 8).proportion_ci(0.95, method="exact")
    print(
        f"{e} {l}: {k}/{n} = {k/n:.2f} (95% CI {ci.low:.2f}-{ci.high:.2f}), p(>1/8) = {binomtest(k, n, 1/8, alternative='greater').pvalue:.2g}"
    )
