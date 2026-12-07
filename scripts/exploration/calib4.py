# Sweep odor strength to get sparse Kenyon cell activity.
# Run from the scripts folder: PYTHONPATH=. python exploration/calib4.py
import numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
net = flysim.Net()
net.restrict(net.mb_mask())
a = net.ann
gl = sorted({t[4:] for t in a.type[a.type.str.startswith("ORN_")]})
pn_of = {g: tuple(sorted(a.type[a.type.str.match(rf"^{g}_(?:ad|l|lv|v|il)\d?PN$")].unique())) for g in gl}
pn_of = {g: v for g, v in pn_of.items() if v}
G = list(pn_of)
kc = a["class"].eq("Kenyon_Cell").to_numpy()
mb = a.type.str.startswith("MBON").to_numpy()
iu = np.triu_indices(8, 1)
for n, hi, lo in [(10, 150, 60), (16, 150, 60), (16, 200, 100), (24, 150, 60), (24, 200, 100)]:
    rng = np.random.default_rng(1)
    odors = [
        {pn_of[G[i]]: (hi if j < n // 2 else lo) for j, i in enumerate(rng.choice(len(G), n, replace=False))}
        for _ in range(8)
    ]
    R = flysim.run(net, odors, t=1.0)
    c = np.corrcoef(R[:, kc])
    nm = (R[:, mb] > 1).sum(1)
    cm = (
        np.corrcoef(R[:, mb][:, R[:, mb].max(0) > 1])
        if (R[:, mb].max(0) > 1).sum() > 2
        else np.full((8, 8), np.nan)
    )
    print(
        f"n_glom={n:2d} rates={hi}/{lo}: KC% {(100*(R[:, kc] > 0).mean(1)).round(1)} KChz(active) {R[:, kc][R[:, kc] > 0].mean():.1f} APL {R[:, net.idx('APL')].mean():.0f} "
        f"KCcorr {c[iu].mean():.2f} | MBONs>1Hz {nm} maxMBON {R[:, mb].max():.0f} MBONcorr {np.nanmean(cm[iu]):.2f}",
        flush=True,
    )
