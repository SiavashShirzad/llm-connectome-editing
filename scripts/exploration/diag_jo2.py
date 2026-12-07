# Same check as diag_jo.py but with the evaluation seeds.
# Run from the scripts folder: PYTHONPATH=. python exploration/diag_jo2.py
import numpy as np, pandas as pd, harness_repair as H, flysim, warnings

warnings.filterwarnings("ignore")
import importlib.util, sys

net = H._n()
a = net.ann
cls = np.where(a["class"].isna(), a.superclass.astype(str), a["class"].astype(str))
alln = cls == "ALLN"
HELD = ["VA2", "DM4", "VM2", "DA2", "DL1", "VA1d", "DM2", "VC1"]
CTRL = {
    "giant_fibre": {"DNp01": 150},
    "backward_walk": {"MDN": 150},
    "antennal_mechano": {("JO-EV1", "JO-EV2", "JO-EV3"): 150},
    "looming": {"LPLC2": 150},
}
d = H.validate(pd.read_feather("/hdd1/NeuroPlastic/runs/repair/r3/edit.feather"))
j = len(HELD) + 2
first = np.zeros(net.N, bool)
first[net.post[np.isin(net.pre, net.idx(["JO-EV1", "JO-EV2", "JO-EV3"]))]] = True
for rate, seed in [(150.0, 7000), (150.0, 7001), (100.0, 7002), (100.0, 7003)]:
    R0 = H._run(None, HELD, seed=seed, rate=rate, controls=CTRL)[j]
    R = H._run(d, HELD, seed=seed, rate=rate, controls=CTRL)[j]
    print(
        f"seed {seed}: unedited touch response has {int((R0[alln] > 150).sum())} local neurons >150 Hz, {int((R0 > 0).sum())} active; repaired {int((R[alln] > 150).sum())}, {int((R > 0).sum())} active; "
        f"similarity all {np.corrcoef(R, R0)[0, 1]:.3f}, direct touch targets {np.corrcoef(R[first], R0[first])[0, 1]:.3f}",
        flush=True,
    )
