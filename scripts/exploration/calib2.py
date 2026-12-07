# Look at odor specificity of PN, Kenyon cell and MBON responses.
# Run from the scripts folder: PYTHONPATH=. python exploration/calib2.py
import numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
np.set_printoptions(precision=2, suppress=True, linewidth=200)
net = flysim.Net()
a = net.ann
odors = ["ORN_DM1", "ORN_DA1", "ORN_V", "ORN_VM2", "ORN_DL5", "ORN_VA2", "ORN_DA2", "ORN_DM4"]
kc = a["class"].eq("Kenyon_Cell").to_numpy()
mb = a.type.str.startswith("MBON").to_numpy()
pn = a.type.str.contains(r"_(?:ad|l|lv|v|il)\d?PN", regex=True).to_numpy()
for ws in (0.35, 0.45):
    R = flysim.run(net, [{o: 150} for o in odors] + [{"DNp01": 150}, {"MDN": 150}], t=1.0, wscale=ws)
    Ro = R[: len(odors)]
    print(
        f"== wscale {ws}: KC active % per odor",
        (100 * (Ro[:, kc] > 0).mean(1)).round(1),
        "PN active",
        (Ro[:, pn] > 0).sum(1),
    )
    print("KC pattern corr:\n", np.corrcoef(Ro[:, kc]))
    # which PN types respond: own glomerulus vs others
    for o, r in list(zip(odors, Ro))[:3]:
        t = a[pn].assign(rate=r[pn]).groupby("type").rate.mean().sort_values(ascending=False)
        print(
            o,
            "top PN types:",
            t.head(6).round(0).to_dict(),
            "| n types >5Hz:",
            int((t > 5).sum()),
            "of",
            len(t),
        )
    M = a[mb].assign(**{o: r[mb] for o, r in zip(odors, Ro)}).groupby("type")[odors].mean()
    print(M[(M > 1).any(axis=1)].round(0).astype(int).T.to_string())
    dl = a.type.str.startswith("DLMn").to_numpy()
    print(
        "DNp01->DLMn Hz",
        R[-2][dl].mean().round(1),
        "active",
        (R[-2] > 0).sum(),
        "| MDN active",
        (R[-1] > 0).sum(),
        "max",
        R[-1].max(),
    )
