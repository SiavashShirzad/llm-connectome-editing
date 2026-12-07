# Does the repair change the antennal touch response? (single run)
# Run from the scripts folder: PYTHONPATH=. python exploration/diag_jo.py
import numpy as np, pandas as pd, harness_repair as H, flysim, warnings

warnings.filterwarnings("ignore")
net = H._n()
a = net.ann
cls = np.where(a["class"].isna(), a.superclass.astype(str), a["class"].astype(str))
jo = net.idx(["JO-EV1", "JO-EV2", "JO-EV3"])
stim = [{("JO-EV1", "JO-EV2", "JO-EV3"): 150}]
alln = cls == "ALLN"
alpn = a.type.str.contains(flysim.PN_RE, regex=True).to_numpy()
first = np.zeros(net.N, bool)
first[net.post[np.isin(net.pre, jo)]] = True
first &= ~alln & ~alpn
motor = np.isin(a.superclass.astype(str), ["vnc_motor", "cb_motor"])
dn = a.superclass.astype(str).eq("descending_neuron").to_numpy()
R0 = flysim.run(net, stim, t=1.0, seed=7000)[0]
print(
    f"unedited JO response: active {int((R0 > 0).sum())}, local neurons >150 Hz {int((R0[alln] > 150).sum())}, PNs active {int((R0[alpn] > 0).sum())} (mean {R0[alpn].mean():.0f} Hz)"
)
for r in ("r1", "r3"):
    d = H.validate(pd.read_feather(f"/hdd1/NeuroPlastic/runs/repair/{r}/edit.feather"))
    R = flysim.run(net, stim, delta=d, t=1.0, seed=7000)[0]
    c = lambda m: np.corrcoef(R[m], R0[m])[0, 1]
    print(
        f"{r}: active {int((R > 0).sum())}, local neurons >150 Hz {int((R[alln] > 150).sum())}, PN mean {R[alpn].mean():.1f} Hz | similarity to unedited: all {c(np.ones(net.N, bool)):.2f}, "
        f"direct JO targets (n={first.sum()}) {c(first):.3f}, descending neurons {c(dn):.3f}, motor neurons {c(motor):.3f}, everything except local neurons+PNs {c(~alln & ~alpn):.3f}"
    )
