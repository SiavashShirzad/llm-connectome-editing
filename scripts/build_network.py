"""Build the signed connection table for the male CNS v1.0 LIF model and cache it."""

import sys, hashlib, os, numpy as np, pandas as pd, pyarrow.feather as pf, pyarrow.compute as pc

d, out, min_syn = sys.argv[1], sys.argv[2], 5
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}  # others -> 0 (our assumption)
os.makedirs(out, exist_ok=True)
ann = pd.read_feather(
    f"{d}/body-annotations-male-cns-v1.0-minconf-0.5.feather",
    columns=["bodyId", "type", "instance", "superclass", "class", "subclass", "somaSide"],
)
ann = ann[ann.type.notna()].sort_values("bodyId").reset_index(drop=True)
nt = pd.read_feather(f"{d}/body-neurotransmitters-male-cns-v1.0.feather", columns=["body", "consensus_nt"])
ann = ann.merge(nt, left_on="bodyId", right_on="body", how="left").drop(columns="body")
ann["sign"] = ann.consensus_nt.map(SIGN).fillna(0).astype(np.int8)
idx = pd.Series(np.arange(len(ann)), index=ann.bodyId.to_numpy())
t = pf.read_table(f"{d}/connectome-weights-male-cns-v1.0-minconf-0.5.feather")
w = t.filter(pc.greater_equal(t["weight"], min_syn)).to_pandas()
w = w[w.body_pre.isin(idx.index) & w.body_post.isin(idx.index)]
pre, post = idx[w.body_pre].to_numpy(np.int32), idx[w.body_post].to_numpy(np.int32)
val = (w.weight.to_numpy() * ann.sign.to_numpy()[pre]).astype(np.float32)  # signed synapse count
k = val != 0
o = np.lexsort((pre[k], post[k]))
pre, post, val = pre[k][o], post[k][o], val[k][o]
ann.to_feather(f"{out}/neurons.feather")
np.save(f"{out}/pre.npy", pre)
np.save(f"{out}/post.npy", post)
np.save(f"{out}/w.npy", val)
h = hashlib.sha256(pre.tobytes() + post.tobytes() + val.tobytes()).hexdigest()
open(f"{out}/checksum.txt", "w").write(h + "\n")
print(f"neurons {len(ann)} edges {len(val)} exc {(val > 0).sum()} inh {(val < 0).sum()} sha256 {h[:16]}")
