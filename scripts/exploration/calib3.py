# Odors given as PN patterns in the mushroom-body circuit.
# Run from the scripts folder: PYTHONPATH=. python exploration/calib3.py
import numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
np.set_printoptions(precision=2, suppress=True, linewidth=220)
net = flysim.Net()
net.restrict(net.mb_mask())
a = net.ann
print("MB circuit neurons", net.mb_mask().sum(), "edges", len(net.w))
gl = sorted({t[4:] for t in a.type[a.type.str.startswith("ORN_")]})
pn_of = {g: sorted(a.type[a.type.str.match(rf"^{g}_(?:ad|l|lv|v|il)\d?PN$")].unique()) for g in gl}
pn_of = {g: v for g, v in pn_of.items() if v}
print(
    len(gl),
    "glomeruli;",
    len(pn_of),
    "with uniglomerular PN types; PN neurons per glom median",
    int(np.median([len(net.idx(v)) for v in pn_of.values()])),
)
rng = np.random.default_rng(0)
G = list(pn_of)
odors = []
for _ in range(8):
    pick = rng.choice(len(G), 6, replace=False)
    odors.append({tuple(pn_of[G[i]]): (120 if j < 3 else 40) for j, i in enumerate(pick)})
kc = a["class"].eq("Kenyon_Cell").to_numpy()
mb = a.type.str.startswith("MBON").to_numpy()
for ws in (1.0, 0.7, 0.5):
    R = flysim.run(net, odors, t=1.0, wscale=ws)
    c = np.corrcoef(R[:, kc])
    cm = np.corrcoef(R[:, mb])
    iu = np.triu_indices(8, 1)
    print(
        f"== wscale {ws}: active {(R > 0).sum(1)}  KC% {(100*(R[:, kc] > 0).mean(1)).round(1)}  KC mean Hz {R[:, kc].mean():.1f}  APL {R[:, net.idx('APL')].mean():.0f}"
    )
    print(
        f"   KC corr mean {np.nanmean(c[iu]):.2f} range {np.nanmin(c[iu]):.2f}..{np.nanmax(c[iu]):.2f} | MBON corr mean {np.nanmean(cm[iu]):.2f} | non-sensory max Hz {R.max():.0f}, n>150Hz {(R > 150).sum(1)}"
    )
    M = (
        a[mb]
        .assign(**{f"o{i}": r[mb] for i, r in enumerate(R)})
        .groupby("type")[[f"o{i}" for i in range(8)]]
        .mean()
    )
    M = M[(M > 2).any(axis=1)]
    print(M.round(0).astype(int).T.iloc[:, :24].to_string())
