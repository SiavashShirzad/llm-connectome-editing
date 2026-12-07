"""LIF simulation of the male CNS v1.0 connectome. Equations and constants follow the Shiu et al. 2024
model code (github.com/philshiu/Drosophila_brain_model, model.py); weights are signed synapse counts."""

import os, numpy as np, pandas as pd, torch

DERIVED = "/hdd1/NeuroPlastic/data/derived"
V0, VTH, TAU_M, TAU_S, TREF, DELAY, WSYN, DT = -52.0, -45.0, 20.0, 5.0, 2.2, 1.8, 0.275, 0.1  # mV, ms


PN_RE = r"_(?:ad|l|lv|v|il)\d?PN"  # antennal-lobe projection neuron types


class Net:
    def __init__(self, derived=DERIVED, sensory_input_only=True, clamp_pn=True):
        self.ann = pd.read_feather(f"{derived}/neurons.feather")
        self.pre, self.post, self.w = (np.load(f"{derived}/{k}.npy") for k in ("pre", "post", "w"))
        if sensory_input_only:
            # sensory neurons are inputs only: drop the connections they receive
            sens = self.ann.superclass.astype(str).str.contains("sensory").to_numpy()
            if clamp_pn:
                # in the mushroom-body model the projection neurons are inputs too
                sens |= self.ann.type.str.contains(PN_RE, regex=True).to_numpy()
            k = ~sens[self.post]
            self.pre, self.post, self.w = self.pre[k], self.post[k], self.w[k]
        self.N = len(self.ann)
        self._types = self.ann.type.to_numpy()

    def restrict(self, mask):
        """Keep only connections whose two ends are both in mask (neuron indexing is unchanged)."""
        k = mask[self.pre] & mask[self.post]
        self.pre, self.post, self.w = self.pre[k], self.post[k], self.w[k]
        return self

    def mb_mask(self):
        """Olfactory mushroom-body circuit: antennal-lobe PNs (inputs), Kenyon cells, APL, DPM, MBONs, DANs."""
        a = self.ann
        return (
            a.type.str.contains(PN_RE, regex=True)
            | a["class"].isin(["Kenyon_Cell", "MBON", "DAN"])
            | a.type.isin(["APL", "DPM"])
        ).to_numpy()

    def idx(self, types):
        types = [types] if isinstance(types, str) else list(types)
        return np.flatnonzero(np.isin(self._types, types))

    def edges(self, delta=None):
        """delta: DataFrame with columns pre, post, w (neuron row indices; w = new signed synapse count)."""
        pre, post, w = self.pre, self.post, self.w
        if delta is not None and len(delta):
            dp, dq, dw = (np.asarray(delta[c]) for c in ("pre", "post", "w"))
            key = post.astype(np.int64) * self.N + pre
            dkey = dq.astype(np.int64) * self.N + dp
            assert len(np.unique(dkey)) == len(dkey), "duplicate edges in delta"
            keep = ~np.isin(key, dkey)
            pre, post = np.concatenate([pre[keep], dp]), np.concatenate([post[keep], dq])
            w = np.concatenate([w[keep], dw]).astype(np.float32)
        return pre, post, w


def run(net, stims, delta=None, t=1.0, seed=0, device=None, wscale=1.0, record=None, bin_ms=10.0):
    """stims: list of {cell_type or tuple of types: rate_hz}. Returns rates (len(stims), N) in Hz."""
    dev, B, N = torch.device(device or os.environ.get("FLY_DEVICE", "cuda:1")), len(stims), net.N
    pre, post, w = net.edges(delta)
    W = (
        torch.sparse_coo_tensor(np.stack([post, pre]), w * (WSYN * wscale), (N, N))
        .coalesce()
        .to_sparse_csr()
        .to(dev)
    )
    p = torch.zeros(N, B, device=dev)
    for b, s in enumerate(stims):
        for ty, r in s.items():
            i = net.idx(ty)
            assert len(i), f"no neurons of type {ty}"
            p[i, b] = r * DT / 1000
    forced = p > 0
    g = torch.Generator(device=dev).manual_seed(seed)
    steps, dl, rf = int(round(t * 1000 / DT)), int(round(DELAY / DT)), int(round(TREF / DT))
    v = torch.full((N, B), V0, device=dev)
    gs = torch.zeros(N, B, device=dev)
    ref = torch.zeros(N, B, dtype=torch.int32, device=dev)
    count = torch.zeros(N, B, device=dev)
    buf = torch.zeros(dl, N, B, device=dev)
    rec = {k: torch.as_tensor(v, device=dev) for k, v in (record or {}).items()}
    nb = int(round(bin_ms / DT))
    trace = {k: torch.zeros(steps // nb, B, device=dev) for k in rec}
    for s in range(steps):
        gs = gs + W @ buf[s % dl]
        act = ref <= 0
        v = torch.where(act, v + DT * (V0 - v + gs) / TAU_M, v)
        gs = torch.where(act, gs - DT * gs / TAU_S, gs)
        spk = ((v > VTH) & act & ~forced) | (torch.rand(N, B, device=dev, generator=g) < p)
        v = torch.where(spk, V0, v)
        gs = torch.where(spk, 0.0, gs)
        ref = torch.where(spk & ~forced, rf, ref - 1)
        count += spk
        buf[s % dl] = spk.float()
        for k, ii in rec.items():
            trace[k][s // nb] += buf[s % dl][ii].mean(0)
    rates = (count / t).T.cpu().numpy()
    if record is None:
        return rates
    return rates, {
        k: (v / (bin_ms / 1000)).T.cpu().numpy() for k, v in trace.items()
    }  # population mean rate (Hz) per bin
