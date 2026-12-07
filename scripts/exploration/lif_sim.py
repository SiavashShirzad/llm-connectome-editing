"""Leaky integrate-and-fire simulation on the male CNS v1.0 connectome (after Shiu et al. 2024)."""

import argparse, time, numpy as np, pandas as pd, pyarrow.feather as pf, pyarrow.compute as pc, torch

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("--stim", default="DNp01")
p.add_argument("--rate", type=float, default=150.0)
p.add_argument("--t", type=float, default=1.0)
p.add_argument("--min_syn", type=int, default=5)
p.add_argument("--device", default="cuda:1")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
d = a.data
V0, VTH, TAU_M, TAU_S, TREF, DELAY, WSYN, DT = -52.0, -45.0, 20.0, 5.0, 2.2, 1.8, 0.275, 0.1  # mV, ms
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}  # others -> 0

ann = pd.read_feather(
    f"{d}/body-annotations-male-cns-v1.0-minconf-0.5.feather", columns=["bodyId", "type", "superclass"]
)
ann = ann[ann.type.notna()].reset_index(drop=True)
nt = pd.read_feather(f"{d}/body-neurotransmitters-male-cns-v1.0.feather", columns=["body", "consensus_nt"])
ann = ann.merge(nt, left_on="bodyId", right_on="body", how="left")
sign = ann.consensus_nt.map(SIGN).fillna(0).to_numpy(np.float32)
N = len(ann)
idx = pd.Series(np.arange(N), index=ann.bodyId.to_numpy())

t = pf.read_table(f"{d}/connectome-weights-male-cns-v1.0-minconf-0.5.feather")
w = t.filter(pc.greater_equal(t["weight"], a.min_syn)).to_pandas()
del t
w = w[w.body_pre.isin(idx.index) & w.body_post.isin(idx.index)]
pre, post = idx[w.body_pre].to_numpy(), idx[w.body_post].to_numpy()
val = w.weight.to_numpy(np.float32) * sign[pre] * WSYN
keep = val != 0
dev = torch.device(a.device)
W = (
    torch.sparse_coo_tensor(np.stack([post[keep], pre[keep]]), val[keep], (N, N))
    .coalesce()
    .to_sparse_csr()
    .to(dev)
)
print(f"neurons {N}  signed edges {int(keep.sum())}  (>= {a.min_syn} synapses)")

stim = torch.tensor(np.flatnonzero(ann.type.to_numpy() == a.stim), device=dev)
assert len(stim), f"no neurons of type {a.stim}"
torch.manual_seed(a.seed)
steps, dl, rf = int(a.t * 1000 / DT), int(round(DELAY / DT)), int(round(TREF / DT))
v = torch.full((N,), V0, device=dev)
g = torch.zeros(N, device=dev)
ref = torch.zeros(N, dtype=torch.int32, device=dev)
count = torch.zeros(N, device=dev)
buf = torch.zeros(dl, N, device=dev)
first = torch.full((N,), float("nan"), device=dev)
t0 = time.time()
for s in range(steps):
    g = g + (W @ buf[s % dl].unsqueeze(1)).squeeze(1)
    active = ref <= 0
    v = torch.where(active, v + DT * (g - (v - V0)) / TAU_M, v)
    g = g - DT * g / TAU_S
    spk = (v >= VTH) & active
    spk[stim] |= torch.rand(len(stim), device=dev) < a.rate * DT / 1000
    v[spk] = V0
    ref = torch.where(spk, rf, ref - 1)
    count += spk
    first = torch.where(spk & first.isnan(), s * DT, first)
    buf[s % dl] = spk.float()
print(f"simulated {a.t:.1f} s in {time.time() - t0:.1f} s wall on {dev}")

ann["rate"] = (count / a.t).cpu().numpy()
ann["first_ms"] = first.cpu().numpy()
act = ann[ann.rate > 0]
print(f"stimulated {a.stim} (n={len(stim)}) at {a.rate} Hz; active neurons: {len(act)} / {N}")
print(act.superclass.value_counts().head(8).to_string())
r = (
    act.groupby("type")
    .agg(n=("rate", "size"), rate_hz=("rate", "mean"), first_ms=("first_ms", "min"))
    .sort_values("rate_hz", ascending=False)
)
print(r.head(25).round(1).to_string())
