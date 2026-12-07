# Basic counts: neuron classes, transmitters, edges.
# Run from the scripts folder: PYTHONPATH=. python exploration/stats.py
import sys, pandas as pd, pyarrow.feather as pf

d = sys.argv[1]
a = pd.read_feather(f"{d}/body-annotations-male-cns-v1.0-minconf-0.5.feather")
nt = pd.read_feather(f"{d}/body-neurotransmitters-male-cns-v1.0.feather")
for c in ["status", "statusLabel", "superclass"]:
    print(a[c].value_counts(dropna=False).head(25).to_string(), "\n")
print("typed:", a.type.notna().sum(), "n types:", a.type.nunique())
m = a.merge(nt, left_on="bodyId", right_on="body", how="left")
print(m[m.type.notna()].consensus_nt.value_counts(dropna=False).to_string())
s = a[a.superclass.astype(str).str.contains("sensory")]
print(s["class"].value_counts(dropna=False).head(20).to_string())
print(s[s["class"].astype(str).str.contains("gust")].type.value_counts().head(30).to_string())
for t in ["DNp01", "MN9", "TTMn", "PSI", "DLMn"]:
    x = a[a.type.astype(str).str.contains(t, regex=False)]
    print(t, x.type.value_counts().head(6).to_dict())
w = pf.read_table(f"{d}/connectome-weights-male-cns-v1.0-minconf-0.5.feather").to_pandas()
ids = set(a.bodyId[a.type.notna()])
k = w.body_pre.isin(ids) & w.body_post.isin(ids)
print(
    "edges all", len(w), "typed-typed", k.sum(), ">=5", (k & (w.weight >= 5)).sum(), "syn", w.weight[k].sum()
)
