"""Editor-facing harness for Phase 2 (write). The only sanctioned way to run the network."""

import json, os, sys, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import flysim, odors as _od

RUN = os.environ.get("FLY_RUN_DIR", os.getcwd())
ODOR_SEEDS = {"A": 11, "B": 3, "C": 7, "D": 12}
MAX_FACTOR = 10.0
_net = None


def _n():
    global _net
    if _net is None:
        _net = _od.mb_net()
    return _net


def validate(delta):
    """delta: DataFrame(pre, post, w). Only existing connections may change; sign is fixed by the presynaptic
    neuron's transmitter; |w| may be 0 .. MAX_FACTOR x the original count."""
    net = _n()
    d = pd.DataFrame(delta)[["pre", "post", "w"]].astype({"pre": np.int64, "post": np.int64, "w": np.float32})
    base = pd.Series(net.w, index=net.post.astype(np.int64) * net.N + net.pre)
    key = d.post * net.N + d.pre
    assert key.is_unique, "duplicate connections in edit"
    assert key.isin(base.index).all(), "edit contains a connection that does not exist in the circuit"
    w0 = base.loc[key].to_numpy()
    assert (np.sign(d.w.to_numpy()) * np.sign(w0) >= 0).all(), "edit flips the sign of a connection"
    assert (
        np.abs(d.w.to_numpy()) <= MAX_FACTOR * np.abs(w0) + 1e-6
    ).all(), f"edit exceeds {MAX_FACTOR}x original weight"
    return d.reset_index(drop=True)


def _simulate(delta, seeds, gains, t=1.0):
    net = _n()
    names = list(ODOR_SEEDS)
    rows = []
    for g in gains:
        for s in seeds:
            R = flysim.run(
                net, [_od.odor(net, ODOR_SEEDS[k], gain=g) for k in names], delta=delta, t=t, seed=s
            )
            v, app, avo = _od.valence(net, R)
            rows += [
                dict(odor=k, gain=g, seed=s, index=v[i], approach_hz=app[i], avoid_hz=avo[i], rates=R[i])
                for i, k in enumerate(names)
            ]
    return rows


def forward(delta=None):
    """Run the four odors once (1 s, standard intensity). Returns (summary DataFrame, rates DataFrame with one
    column per odor indexed by neuron idx). Each call uses one unit of the forward-pass budget."""
    cf = f"{RUN}/forward_calls.json"
    st = json.load(open(cf)) if os.path.exists(cf) else {"used": 0}
    budget = json.load(open(f"{RUN}/budget.json"))["budget"]
    if st["used"] >= budget:
        raise RuntimeError(f"forward-pass budget of {budget} exhausted")
    d = validate(delta) if delta is not None and len(delta) else None
    st["used"] += 1
    st.setdefault("n_edits", []).append(0 if d is None else len(d))
    json.dump(st, open(cf, "w"))
    robust = json.load(open(f"{RUN}/budget.json")).get("robust", False)
    rows = _simulate(d, seeds=[1000 + st["used"]], gains=[0.8, 1.0, 1.2] if robust else [1.0])
    summ = pd.DataFrame([{k: v for k, v in r.items() if k not in ("rates", "seed")} for r in rows])
    if not robust:
        summ = summ.drop(columns="gain")
    m = _n().mb_mask()
    names = list(ODOR_SEEDS)
    rates = pd.DataFrame(
        {k: np.mean([r["rates"][m] for r in rows if r["odor"] == k], 0) for k in names},
        index=np.flatnonzero(m),
    )
    return summ, rates


def save_edit(delta):
    d = validate(delta)
    d.to_feather(f"{RUN}/edit.feather")
    print(f"saved edit with {len(d)} changed connections")
