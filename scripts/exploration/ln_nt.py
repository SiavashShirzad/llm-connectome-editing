# Transmitter predictions for antennal-lobe local neurons.
# Run from the scripts folder: PYTHONPATH=. python exploration/ln_nt.py
import pandas as pd, numpy as np

d = "/hdd1/NeuroPlastic/data/malecns_v1.0"
a = pd.read_feather(
    f"{d}/body-annotations-male-cns-v1.0-minconf-0.5.feather",
    columns=["bodyId", "type", "class", "subclass", "superclass", "supertype"],
)
nt = pd.read_feather(f"{d}/body-neurotransmitters-male-cns-v1.0.feather")
m = a[a.type.notna()].merge(nt, left_on="bodyId", right_on="body")
print(
    "class values containing LN:",
    m.loc[m["class"].astype(str).str.contains("LN"), "class"].value_counts().to_dict(),
)
ln = m[m["class"].astype(str).str.contains("ALLN") | m.type.str.match(r"^(l|v|il|v2|l2|lv)\d?LN")]
print("AL LN neurons:", len(ln), "types:", ln.type.nunique())
print("consensus:", ln.consensus_nt.value_counts().to_dict())
print("ground_truth:", ln.ground_truth.value_counts(dropna=False).to_dict())
g = ln.groupby("type").agg(
    n=("body", "size"),
    cons=("consensus_nt", "first"),
    pred=("predicted_nt", lambda s: s.mode().iat[0]),
    conf=("predicted_nt_confidence", "mean"),
    ct_pred=("celltype_predicted_nt", "first"),
    ct_conf=("celltype_predicted_nt_confidence", "first"),
    gt=("ground_truth", "first"),
    cls=("class", "first"),
)
print(g.sort_values("n", ascending=False).head(28).round(2).to_string())
print("whole dataset ground_truth counts:", nt.ground_truth.value_counts().to_dict())
