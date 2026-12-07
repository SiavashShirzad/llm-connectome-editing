# Check odor responses in the whole-brain model at several weight scales.
# Run from the scripts folder: PYTHONPATH=. python exploration/calib.py
import sys, numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
odors = ["ORN_DM1", "ORN_DA1", "ORN_V", "ORN_VM2", "ORN_DL5", "ORN_VA2"]
for sio in (False, True):
    net = flysim.Net(sensory_input_only=sio)
    a = net.ann
    kc = a["class"].eq("Kenyon_Cell").to_numpy()
    mb = a.type.str.startswith("MBON").to_numpy()
    pn = a.type.str.contains(r"_(?:ad|l|lv|v|il)\d?PN", regex=True).to_numpy()
    orn = a.type.str.startswith("ORN_").to_numpy()
    for ws in (1.0, 0.5, 0.35, 0.25, 0.15):
        R = flysim.run(net, [{o: 150} for o in odors], t=0.5, wscale=ws)
        stim_orn = np.stack([np.isin(a.type, [o]) for o in odors])
        leak = np.mean([(r[orn & ~s] > 0).sum() for r, s in zip(R, stim_orn)])

        def corr(m):
            c = np.corrcoef(R[:, m] + 1e-9 * np.random.rand(len(odors), m.sum()))
            return c[np.triu_indices(len(odors), 1)].mean()

        print(
            f"sens_in_only={sio!s:5s} wscale={ws:4.2f} active={np.mean((R > 0).sum(1)):7.0f} leakORN={leak:6.0f} PNact={np.mean((R[:, pn] > 0).sum(1)):5.0f} "
            f"KC%={100*np.mean(R[:, kc] > 0):5.1f} KChz={R[:, kc].mean():5.1f} MBONact={np.mean((R[:, mb] > 0).sum(1)):4.0f} APL={R[:, net.idx('APL')].mean():5.0f} "
            f"corrPN={corr(pn):.2f} corrKC={corr(kc):.2f} corrMBON={corr(mb):.2f}",
            flush=True,
        )
