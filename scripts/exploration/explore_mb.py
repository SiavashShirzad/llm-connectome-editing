# List olfactory and mushroom-body cell types in the annotations.
# Run from the scripts folder: PYTHONPATH=. python exploration/explore_mb.py
import sys, pandas as pd

d = sys.argv[1]
a = pd.read_feather(f"{d}/body-annotations-male-cns-v1.0-minconf-0.5.feather")
a = a[a.type.notna()]
nt = pd.read_feather(f"{d}/body-neurotransmitters-male-cns-v1.0.feather", columns=["body", "consensus_nt"])
a = a.merge(nt, left_on="bodyId", right_on="body", how="left")


def show(name, m, n=60):
    x = a[m]
    vc = x.groupby("type").agg(
        n=("bodyId", "size"),
        nt=("consensus_nt", lambda s: s.mode().iat[0] if s.notna().any() else None),
        sc=("superclass", "first"),
        cl=("class", "first"),
    )
    print(f"## {name}: {len(x)} neurons, {len(vc)} types")
    print(vc.head(n).to_string())
    print()


t = a.type.astype(str)
show(
    "olfactory sensory",
    a["class"].astype(str).eq("olfactory") & a.superclass.astype(str).str.contains("sensory"),
    70,
)
show("MBON", t.str.startswith("MBON"), 50)
show("KC", t.str.startswith("KC"), 30)
show("APL/DPM", t.isin(["APL", "DPM"]))
show("PAM/PPL", t.str.startswith("PAM") | t.str.startswith("PPL1"), 40)
pn = t.str.contains("PN") & t.str.match(r"^(D|V|DA|DL|DM|DC|DP|VA|VC|VL|VM)\d?")
print("PN-like types:", a[pn].type.nunique(), a[pn].type.value_counts().head(25).to_dict())
print("class values:", a["class"].value_counts().head(40).to_dict())
show("gustatory subclass", a["class"].astype(str).eq("gustatory"), 5)
print(a[a["class"].astype(str).eq("gustatory")].subclass.value_counts(dropna=False).head(15).to_dict())
for k in ["MDN", "MN9", "DNp01", "aDN", "JO-", "LPLC2", "DNa02", "oviDN", "pC1", "P1_"]:
    x = a[t.str.contains(k, regex=False)]
    print(k, x.type.value_counts().head(8).to_dict())
