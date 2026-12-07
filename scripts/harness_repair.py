"""Editor-facing harness for the whole-brain repair task (odor-evoked runaway activity)."""

import json, os, sys, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import flysim

RUN = os.environ.get("FLY_RUN_DIR", os.getcwd())
TRAIN = ["DM1", "DA1", "V", "DL5"]
CONTROLS = {"giant_fibre": {"DNp01": 150}, "backward_walk": {"MDN": 150}}
MAX_FACTOR = 10.0
_net = None


def _n():
    global _net
    if _net is None:
        _net = flysim.Net(clamp_pn=False)
    return _net


def pn_mask():
    return _n().ann.type.str.contains(flysim.PN_RE, regex=True).to_numpy()


def cognate(g):
    return np.flatnonzero(_n().ann.type.str.match(rf"^{g}_(?:ad|l|lv|v|il)\d?PN$").to_numpy())


def validate(delta):
    net = _n()
    d = pd.DataFrame(delta)[["pre", "post", "w"]].astype({"pre": np.int64, "post": np.int64, "w": np.float32})
    key = d.post * net.N + d.pre
    assert key.is_unique, "duplicate connections in edit"
    bk = net.post.astype(np.int64) * net.N + net.pre
    o = np.argsort(bk)
    pos = np.searchsorted(bk[o], key.to_numpy())
    assert (pos < len(bk)).all() and (
        bk[o][np.minimum(pos, len(bk) - 1)] == key.to_numpy()
    ).all(), "edit contains a connection that does not exist"
    w0 = net.w[o][pos]
    assert (np.sign(d.w.to_numpy()) * np.sign(w0) >= 0).all(), "edit flips the sign of a connection"
    assert (
        np.abs(d.w.to_numpy()) <= MAX_FACTOR * np.abs(w0) + 1e-6
    ).all(), f"edit exceeds {MAX_FACTOR}x original weight"
    return d.reset_index(drop=True)


def odor_scores(R, gloms):
    """R: (len(gloms), N) rates. Returns dict of specificity metrics over projection neurons (PNs)."""
    pn = pn_mask()
    P = R[:, pn]
    pn_idx = np.flatnonzero(pn)
    iu = np.triu_indices(len(gloms), 1)
    c = np.corrcoef(P + 1e-9 * np.random.default_rng(0).random(P.shape))[iu]
    own = np.array([R[i, cognate(g)].mean() for i, g in enumerate(gloms)])
    other = np.array(
        [np.delete(P[i], np.searchsorted(pn_idx, cognate(g))).mean() for i, g in enumerate(gloms)]
    )
    return dict(
        pn_similarity=float(np.nanmean(c)),
        own_channel_hz=own.round(1).tolist(),
        other_channels_hz=other.round(1).tolist(),
        active_neurons=(R > 0).sum(1).tolist(),
        neurons_over_150hz=(R > 150).sum(1).tolist(),
    )


def _run(delta, gloms, seed, rate=150.0, controls=CONTROLS):
    stims = [{f"ORN_{g}": rate} for g in gloms] + list(controls.values())
    return flysim.run(_n(), stims, delta=delta, t=1.0, seed=seed)


def forward(delta=None):
    """One forward pass: the four training odors plus two non-olfactory control stimuli, 1 s each.
    Returns (summary dict, rates DataFrame indexed by neuron idx with one column per stimulus)."""
    cf = f"{RUN}/forward_calls.json"
    st = json.load(open(cf)) if os.path.exists(cf) else {"used": 0}
    budget = json.load(open(f"{RUN}/budget.json"))["budget"]
    if st["used"] >= budget:
        raise RuntimeError(f"forward-pass budget of {budget} exhausted")
    d = validate(delta) if delta is not None and len(delta) else None
    st["used"] += 1
    st.setdefault("n_edits", []).append(0 if d is None else len(d))
    json.dump(st, open(cf, "w"))
    R = _run(d, TRAIN, seed=1000 + st["used"])
    base = np.load(f"{RUN}/baseline_controls.npy")
    summ = odor_scores(R[: len(TRAIN)], TRAIN)
    summ["control_similarity_to_unedited"] = {
        k: float(np.corrcoef(R[len(TRAIN) + i], base[i])[0, 1]) for i, k in enumerate(CONTROLS)
    }
    cols = [f"odor_{g}" for g in TRAIN] + list(CONTROLS)
    return summ, pd.DataFrame({c: R[i] for i, c in enumerate(cols)})


def save_edit(delta):
    d = validate(delta)
    d.to_feather(f"{RUN}/edit.feather")
    print(f"saved edit with {len(d)} changed connections")
