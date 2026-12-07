# Quick test that the runaway state can be fixed at all.
# Run from the scripts folder: PYTHONPATH=. python exploration/feas_repair.py
import numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
net = flysim.Net(clamp_pn=False)
a = net.ann
ty = a.type.to_numpy()
gl = ["DM1", "DA1", "V", "DL5", "VA2", "DM4", "VM2", "DA2"]
pn = a.type.str.contains(flysim.PN_RE, regex=True).to_numpy()
cog = [np.flatnonzero(a.type.str.match(rf"^{g}_(?:ad|l|lv|v|il)\d?PN$").to_numpy()) for g in gl]
alln = a["class"].astype(str).eq("ALLN").to_numpy()


def metrics(delta, tag):
    R = flysim.run(net, [{f"ORN_{g}": 150} for g in gl] + [{"DNp01": 150}, {"MDN": 150}], delta=delta, t=1.0)
    Ro = R[:8]
    c = np.corrcoef(Ro[:, pn] + 1e-9 * np.random.rand(8, pn.sum()))[np.triu_indices(8, 1)]
    own = [Ro[i, cog[i]].mean() for i in range(8)]
    other = [np.delete(Ro[i, pn], np.searchsorted(np.flatnonzero(pn), cog[i])).mean() for i in range(8)]
    print(
        f"{tag:34s} PNcorr {np.nanmean(c):.2f} | own-glom PN Hz {np.round(own).astype(int)} | other PN Hz {np.round(other).astype(int)} | active {(Ro > 0).sum(1)} | LN>150Hz {((Ro[:, alln] > 150).sum(1))}",
        flush=True,
    )
    return R


R0 = metrics(None, "unedited")
exc = alln[net.pre] & alln[net.post] & (net.w > 0)
print("excitatory LN->LN edges:", exc.sum(), "synapses", net.w[exc].sum())
for name, m in [
    ("zero lLN1_bc->lLN1_bc", (ty[net.pre] == "lLN1_bc") & (ty[net.post] == "lLN1_bc")),
    ("zero all excitatory LN->LN", exc),
    ("zero all excitatory LN outputs", alln[net.pre] & (net.w > 0)),
]:
    d = pd.DataFrame({"pre": net.pre[m], "post": net.post[m], "w": np.zeros(m.sum(), np.float32)})
    R = metrics(d, f"{name} ({m.sum()} edges)")
    print(
        "   non-olfactory corr with unedited: DNp01 %.3f MDN %.3f"
        % (np.corrcoef(R[8], R0[8])[0, 1], np.corrcoef(R[9], R0[9])[0, 1])
    )
