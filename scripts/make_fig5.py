"""Figure 5: where the successful edits sit in the brain (neuron skeletons) and what they change."""

import sys, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import flysim

SWC = "/hdd1/NeuroPlastic/data/malecns_bucket/v1.0/segmentation/skeletons-malecns/skeletons-swc"
RUNS, F = "/hdd1/NeuroPlastic/runs", "/hdd1/NeuroPlastic/paper/figures"
COL = {
    "ln": "#0072B2",
    "orn": "#E69F00",
    "pn": "#009E73",
    "kc": "#0072B2",
    "avoid": "#CC79A7",
    "approach": "#009E73",
    "grey": "#c8c8c8",
    "ink": "#191919",
    "ink2": "#666666",
}
plt.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "font.family": "Liberation Sans",
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)
XA, YA = 0, 1  # skeleton axes used for the 2D view (set from argv to try other projections)
if len(sys.argv) > 2:
    XA, YA = int(sys.argv[1]), int(sys.argv[2])


def segs(body):
    """Line segments (child \u2192 parent) of one skeleton in the chosen 2D projection."""
    try:
        s = np.loadtxt(f"{SWC}/{body}.swc", comments="#", ndmin=2)
    except OSError:
        return np.zeros((0, 2, 2))
    idx = {int(i): k for k, i in enumerate(s[:, 0])}
    ok = s[:, 6] > 0
    par = np.array([idx[int(p)] for p in s[ok, 6]])
    return np.stack([s[ok][:, [2 + XA, 2 + YA]], s[par][:, [2 + XA, 2 + YA]]], 1)


def draw(ax, bodies, color, lw=0.25, alpha=0.6, z=2):
    for b in bodies:
        ax.add_collection(
            LineCollection(segs(b), colors=color, linewidths=lw, alpha=alpha, zorder=z, rasterized=True)
        )


ann = pd.read_feather("/hdd1/NeuroPlastic/data/derived/neurons.feather")
body = ann.bodyId.to_numpy()
ty = ann.type.to_numpy()
raw = pd.read_feather(
    "/hdd1/NeuroPlastic/data/malecns_v1.0/body-annotations-male-cns-v1.0-minconf-0.5.feather",
    columns=["bodyId", "somaLocation"],
)
soma = np.stack(raw.somaLocation[raw.somaLocation.notna()].to_numpy())
rng = np.random.default_rng(0)

# edits: repair by agent L1 (extinguish) and L3 (decouple); rewrite by a multi-intensity agent
net = flysim.Net(clamp_pn=False)
N = net.N
key = net.post.astype(np.int64) * N + net.pre
o = np.argsort(key)


def w0(d):
    return net.w[o][np.searchsorted(key[o], d.post.to_numpy() * N + d.pre.to_numpy())]


L1 = pd.read_feather(f"{RUNS}/repair/r1/edit.feather")
L3 = pd.read_feather(f"{RUNS}/repair/r3/edit.feather")
VR = pd.read_feather(f"{RUNS}/write_v3/robust_20_r1/edit.feather")
cls = np.where(ann["class"].isna(), ann.superclass.astype(str), ann["class"].astype(str))
ln_ids = np.unique(L1.pre)
pn_mask = ann.type.str.contains(flysim.PN_RE, regex=True).to_numpy()
stats = {}
for nm, d in (("L1", L1), ("L3", L3)):
    to_pn = cls[d.post] == "ALPN"
    to_ln = cls[d.post] == "ALLN"
    b = np.abs(w0(d))
    nw = np.abs(d.w.to_numpy())
    stats[nm] = dict(
        neurons=len(np.unique(d.pre)),
        ln_pn=(int(to_pn.sum()), int(b[to_pn].sum()), int(nw[to_pn].sum())),
        ln_ln=(int(to_ln.sum()), int(b[to_ln].sum()), int(nw[to_ln].sum())),
    )
kc_ids = np.unique(VR.pre)
vb = np.abs(w0(VR))
up = VR.w.to_numpy() > vb + 1e-6
dn = VR.w.to_numpy() < vb - 1e-6
stats["VR"] = dict(
    kcs=len(kc_ids),
    up=(int(up.sum()), int(vb[up].sum()), int(VR.w[up].sum())),
    down=(int(dn.sum()), int(vb[dn].sum()), int(VR.w[dn].sum())),
    up_types=pd.Series(ty[VR.post[up]]).value_counts().to_dict(),
    down_types=pd.Series(ty[VR.post[dn]]).value_counts().to_dict(),
)
print(stats)

fig = plt.figure(figsize=(7.2, 8.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 0.95, 0.8], hspace=0.22, wspace=0.08)


def base(ax, title):
    k = rng.choice(len(soma), 40000, replace=False)
    ax.scatter(soma[k, XA], soma[k, YA], s=0.15, color=COL["grey"], linewidths=0, zorder=1, rasterized=True)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(title)


def label(ax, x, y, txt, col):
    ax.text(
        x,
        y,
        txt,
        transform=ax.transAxes,
        color=COL["ink"],
        fontsize=7,
        va="center",
        bbox=dict(fc="white", ec=col, lw=1.2, boxstyle="round,pad=0.25"),
    )


def panel(ax, s):
    ax.text(-0.06, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


# a: repair — the edited local neurons, with one odor channel for scale
ax = fig.add_subplot(gs[0, 0])
base(ax, "Repair: edited local neurons")
draw(ax, body[ln_ids], COL["ln"], lw=0.12, alpha=0.35)
draw(ax, body[net.idx("ORN_DM1")][:25], COL["orn"], lw=0.25, alpha=0.7, z=3)
draw(ax, body[net.idx("DM1_lPN")], COL["pn"], lw=0.5, alpha=0.95, z=4)
label(ax, 0.02, 0.14, f"{len(ln_ids)} excitatory local neurons (agent L1)", COL["ln"])
label(ax, 0.02, 0.065, "DM1 receptor neurons (25 shown)", COL["orn"])
label(ax, 0.02, -0.01, "DM1 projection neurons", COL["pn"])
panel(ax, "a")
# b: rewrite — odor-A-selective Kenyon cells and the output neurons they were re-weighted onto
ax = fig.add_subplot(gs[0, 1])
base(ax, "Rewrite: edited Kenyon cells")
draw(ax, body[rng.choice(kc_ids, min(80, len(kc_ids)), replace=False)], COL["kc"], lw=0.2, alpha=0.5)
draw(ax, body[net.idx(["MBON06", "MBON01", "MBON05"])], COL["avoid"], lw=0.4, alpha=0.9, z=3)
draw(ax, body[net.idx("MBON18")], COL["approach"], lw=0.4, alpha=0.9, z=4)
label(ax, 0.02, 0.14, f"odor-A-selective Kenyon cells (80 of {len(kc_ids)})", COL["kc"])
label(ax, 0.02, 0.065, "avoidance output neurons (MBON01/05/06)", COL["avoid"])
label(ax, 0.02, -0.01, "approach output neuron (MBON18)", COL["approach"])
panel(ax, "b")


def node(ax, x, y, txt, col, w=1.7, h=0.85):
    ax.add_patch(
        matplotlib.patches.FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            fc="white",
            ec=col,
            lw=1.4,
        )
    )
    ax.text(x, y, txt, ha="center", va="center", fontsize=6.8)


def arrow(ax, p, q, col, lw, ls="-", rad=0.0, txt=None, tp=None):
    ax.annotate(
        "",
        xy=q,
        xytext=p,
        arrowprops=dict(
            arrowstyle="-|>", color=col, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2
        ),
    )
    if txt:
        ax.text(*tp, txt, fontsize=6.3, color=COL["ink"], ha="center", va="center")


# c: repair circuit, two strategies
ax = fig.add_subplot(gs[1, :])
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(-0.7, 5.2)
ax.set_title("Repair: what was changed (two strategies)")
panel(ax, "c")
for x0, nm, strat in ((0.1, "L1", "extinguish"), (5.1, "L3", "decouple")):
    s = stats[nm]
    ax.text(x0 + 2.3, 4.95, f"agent {nm}: {strat}", ha="center", fontsize=7.2, fontweight="bold")
    node(ax, x0 + 0.9, 3.9, "receptor\nneurons", COL["orn"], 1.5)
    node(ax, x0 + 3.8, 3.9, "own-channel\nprojection neurons", COL["pn"], 2.0)
    node(ax, x0 + 0.95, 1.5, "excitatory\nlocal neurons", COL["ln"], 1.6)
    node(ax, x0 + 3.8, 1.5, "all other\nprojection neurons", COL["pn"], 2.0)
    arrow(ax, (x0 + 1.65, 3.9), (x0 + 2.8, 3.9), COL["ink2"], 1.2)
    arrow(ax, (x0 + 0.9, 3.55), (x0 + 0.9, 1.85), COL["ink2"], 1.0)
    a, b, c = s["ln_pn"]
    cut = "#D55E00"
    arrow(
        ax,
        (x0 + 1.75, 1.5),
        (x0 + 2.8, 1.5),
        cut,
        1.6,
        "--",
        txt=f"{a:,} connections\n{b:,} \u2192 {c:,} synapses",
        tp=(x0 + 3.8, 0.6),
    )
    arrow(ax, (x0 + 1.6, 1.85), (x0 + 3.2, 3.55), cut, 1.2, "--")
    if s["ln_ln"][0]:
        a, b, c = s["ln_ln"]
        arrow(
            ax,
            (x0 + 0.45, 1.05),
            (x0 + 1.45, 1.05),
            cut,
            1.4,
            "--",
            rad=1.0,
            txt=f"loop among local neurons:\n{a:,} connections, {b:,} \u2192 {c:,} synapses",
            tp=(x0 + 1.25, -0.35),
        )
    else:
        arrow(
            ax,
            (x0 + 0.45, 1.05),
            (x0 + 1.45, 1.05),
            COL["ln"],
            1.4,
            rad=1.0,
            txt="loop among local neurons:\nleft intact",
            tp=(x0 + 1.25, -0.35),
        )
ax.plot([4.05, 4.5], [4.95, 4.95], color="#D55E00", lw=1.5, ls="--")
ax.text(4.58, 4.95, "weakened or removed", fontsize=6, va="center")
ax.text(4.4, 2.75, "weakened or removed", fontsize=6.5, va="center")
# d: rewrite circuit
ax = fig.add_subplot(gs[2, :])
ax.axis("off")
ax.set_xlim(-1.5, 11.5)
ax.set_ylim(0, 5.2)
ax.set_title("Rewrite: what was changed")
panel(ax, "d")
s = stats["VR"]
node(ax, 1.3, 2.6, "odor A\ninput", COL["orn"], 1.5)
node(ax, 4.3, 2.6, f"{s['kcs']} odor-A-selective\nKenyon cells", COL["kc"], 2.3)
node(ax, 8.2, 4.0, "approach\noutput neuron", COL["approach"], 2.0)
node(ax, 8.2, 1.2, "avoidance\noutput neurons", COL["avoid"], 2.0)
arrow(ax, (2.05, 2.6), (3.15, 2.6), COL["ink2"], 1.2)
a, b, c = s["down"]
arrow(
    ax,
    (5.45, 2.9),
    (7.2, 3.9),
    "#D55E00",
    1.5,
    "--",
    txt=f"{a} connections removed\n({b:,} \u2192 {c:,} synapses)",
    tp=(5.4, 4.3),
)
a, b, c = s["up"]
arrow(
    ax,
    (5.45, 2.3),
    (7.2, 1.3),
    COL["ln"],
    2.6,
    txt=f"{a} connections strengthened\n({b:,} \u2192 {c:,} synapses)",
    tp=(5.3, 0.9),
)
ax.text(
    10.6, 2.6, "odor A:\napproach\nbecomes\navoidance", ha="center", va="center", fontsize=6.8, style="italic"
)
fig.savefig(f"{F}/fig_paths.png", dpi=230, bbox_inches="tight")
fig.savefig(f"{F}/fig_paths.pdf", dpi=300, bbox_inches="tight")
print("fig5 written")
