"""Animated 3D view of one agent (M20-1) editing the mushroom-body circuit, test simulation by test simulation.
Scores are re-simulated here for every candidate edit the agent tried (three odor strengths, fixed seeds)."""
import os, json, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
import flysim, harness, odors

RUN = "/hdd1/NeuroPlastic/runs/write_v3/robust_20_r1"
SWC = "/hdd1/NeuroPlastic/data/malecns_bucket/v1.0/segmentation/skeletons-malecns/skeletons-swc"
OUT = "/hdd1/NeuroPlastic/docs"
STEPS = ["d03", "d04", "d05", "d07", "d08", "d09", "d10", "d11"]  # the agent's eight test simulations, in order
FINAL = "d09"  # the one it submitted
BG, INK, DIM = "#0d1117", "#e6edf3", "#8b949e"
COL = {"A": "#ffa657", "B": "#79c0ff", "C": "#a5d6ff", "D": "#56d4dd", "kc": "#58a6ff", "avoid": "#f778ba", "approach": "#3fb950"}

net = harness._n()
ann = net.ann
body = ann.bodyId.to_numpy()
names = list(harness.ODOR_SEEDS)
app_idx, avo_idx = net.idx(odors.APPROACH), net.idx(odors.AVOID)


def score(delta):
    """Mean valence score per odor over three odor strengths, plus approach/avoidance rates for odor A."""
    v, ap, av = [], [], []
    for g in (0.8, 1.0, 1.2):
        R = flysim.run(net, [odors.odor(net, harness.ODOR_SEEDS[k], gain=g) for k in names], delta=delta, t=1.0, seed=4000)
        vi, a, b = odors.valence(net, R)
        v.append(vi), ap.append(a[0]), av.append(b[0])
    return dict(index=np.mean(v, 0).tolist(), approach_hz=float(np.mean(ap)), avoid_hz=float(np.mean(av)))


cache = f"{RUN}/gif_scores.json"
if os.path.exists(cache):
    S = json.load(open(cache))
else:
    S = {"base": score(None)}
    for s in STEPS:
        d = harness.validate(pd.read_feather(f"{RUN}/{s}.feather"))
        S[s] = score(d) | {"n_edits": len(d)}
        print(s, S[s], flush=True)
    json.dump(S, open(cache, "w"))


def skeleton(b):
    """3D line segments of one neuron. Axes are reordered so that 'up' in the brain is up on screen."""
    try:
        s = np.loadtxt(f"{SWC}/{b}.swc", comments="#", ndmin=2)
    except OSError:
        return np.zeros((0, 2, 3))
    pos = {int(i): k for k, i in enumerate(s[:, 0])}
    ok = s[:, 6] > 0
    par = np.array([pos[int(p)] for p in s[ok, 6]])
    xyz = np.stack([s[:, 2], s[:, 4], -s[:, 3]], 1)
    return np.stack([xyz[ok], xyz[par]], 1)


raw = pd.read_feather("/hdd1/NeuroPlastic/data/malecns_v1.0/body-annotations-male-cns-v1.0-minconf-0.5.feather", columns=["bodyId", "somaLocation"])
soma = np.stack(raw.somaLocation[raw.somaLocation.notna()].to_numpy())
rng = np.random.default_rng(0)
soma = soma[rng.choice(len(soma), 22000, replace=False)]
soma = np.stack([soma[:, 0], soma[:, 2], -soma[:, 1]], 1)

edits = {s: harness.validate(pd.read_feather(f"{RUN}/{s}.feather")) for s in STEPS}
all_kc = np.unique(np.concatenate([d.pre.to_numpy() for d in edits.values()]))
show_kc = rng.choice(all_kc, min(70, len(all_kc)), replace=False)  # Kenyon cells drawn (a sample, for speed)
kc_seg = {k: skeleton(body[k]) for k in show_kc}
avo_seg = np.concatenate([skeleton(body[i]) for i in net.idx(["MBON06", "MBON01", "MBON05"])])
app_seg = np.concatenate([skeleton(body[i]) for i in net.idx("MBON18")])
mb = np.concatenate([avo_seg.reshape(-1, 3), app_seg.reshape(-1, 3)])
cen, half = (mb.min(0) + mb.max(0)) / 2, (mb.max(0) - mb.min(0)).max() * 0.75

base = S["base"]["index"]
frames, n_hold, n_final = [], 9, 26
total = len(STEPS) * n_hold + n_final
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10})
for f in range(total):
    k = min(f // n_hold, len(STEPS) - 1)
    done = f >= len(STEPS) * n_hold
    step = FINAL if done else STEPS[k]
    d, sc = edits[step], S[step]
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.0, 0.16, 0.58, 0.72], projection="3d", facecolor=BG)
    ax.scatter(*soma.T, s=0.6, color=DIM, alpha=0.16, linewidths=0, depthshade=False)
    active = set(d.pre.to_numpy())
    on = [kc_seg[q] for q in show_kc if q in active]
    off = [kc_seg[q] for q in show_kc if q not in active]
    if off:
        ax.add_collection3d(Line3DCollection(np.concatenate(off), colors=DIM, linewidths=0.25, alpha=0.18))
    if on:
        ax.add_collection3d(Line3DCollection(np.concatenate(on), colors=COL["kc"], linewidths=0.45, alpha=0.75))
    a_av = 0.25 + 0.7 * min(sc["avoid_hz"] / 15.0, 1.0)   # output neurons get brighter as they fire more
    a_ap = 0.25 + 0.7 * min(sc["approach_hz"] / 8.0, 1.0)
    ax.add_collection3d(Line3DCollection(avo_seg, colors=COL["avoid"], linewidths=0.7, alpha=a_av))
    ax.add_collection3d(Line3DCollection(app_seg, colors=COL["approach"], linewidths=0.7, alpha=a_ap))
    ax.set_xlim(cen[0] - half, cen[0] + half), ax.set_ylim(cen[1] - half, cen[1] + half), ax.set_zlim(cen[2] - half, cen[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.75), ax.set_axis_off()
    ax.view_init(elev=8, azim=-90 + 32 * np.sin(2 * np.pi * f / total))

    fig.text(0.03, 0.93, "An AI agent edits a simulated fly brain", color=INK, fontsize=16, fontweight="bold")
    fig.text(0.03, 0.885, "Goal given in words: make smell A aversive, leave other smells alone. No training.", color=DIM, fontsize=10)
    for y, c, t in ((0.16, COL["kc"], "Kenyon cells whose connections are edited"), (0.115, COL["avoid"], f"avoidance output neurons   {sc['avoid_hz']:.1f} spikes/s"),
                    (0.07, COL["approach"], f"approach output neuron   {sc['approach_hz']:.1f} spikes/s")):
        fig.text(0.035, y, "●", color=c, fontsize=11, va="center")
        fig.text(0.058, y, t, color=INK, fontsize=9.5, va="center")

    bx = fig.add_axes([0.63, 0.27, 0.33, 0.47], facecolor=BG)
    xs = np.arange(1, len(STEPS) + 1)
    upto = len(STEPS) if done else k + 1
    for j, nm in enumerate(names):
        ys = [base[j]] + [S[s]["index"][j] for s in STEPS[:upto]]
        bx.plot(np.arange(0, upto + 1), ys, color=COL[nm], lw=2.6 if nm == "A" else 1.4, marker="o", ms=5 if nm == "A" else 3, zorder=3 if nm == "A" else 2)
        if nm == "A":
            sub = STEPS.index(FINAL) + 1
            if done:
                bx.scatter([sub], [ys[sub]], s=150, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=5)
                bx.text(sub, ys[sub] - 0.14, f"submitted: {ys[sub]:+.2f}".replace("-", "−"), color=INK, fontsize=9, ha="center", va="top")
            lab = "A" if done else f"A  {ys[-1]:+.2f}".replace("-", "−")
            bx.text(upto + 0.18, ys[-1], lab, color=COL[nm], fontsize=10.5, va="center", fontweight="bold")
    oth = np.mean([S[STEPS[upto - 1]]["index"][j] for j in (1, 2, 3)])
    bx.text(upto + 0.18, oth, "B, C, D", color=COL["B"], fontsize=9.5, va="center")
    bx.axhline(-0.3, color=DIM, lw=0.9, ls=":")
    bx.text(len(STEPS) + 2.1, -0.27, "target: below −0.30", color=DIM, fontsize=8.5, va="bottom", ha="right")
    bx.axhline(0, color="#30363d", lw=0.8)
    bx.set_xlim(-0.3, len(STEPS) + 2.2), bx.set_ylim(-1, 1)
    bx.set_xticks(range(0, len(STEPS) + 1)), bx.set_xticklabels(["start"] + [str(i) for i in xs], color=DIM, fontsize=8.5)
    bx.set_yticks([-1, -0.5, 0, 0.5, 1]), bx.set_yticklabels(["−1\navoid", "", "0", "", "+1\napproach"], color=DIM, fontsize=8.5)
    bx.set_xlabel("test simulation", color=DIM, fontsize=9.5)
    bx.set_title("Response to each smell", color=INK, fontsize=11, loc="left", pad=8)
    for sp in bx.spines.values():
        sp.set_color("#30363d")
    bx.tick_params(colors=DIM, length=3)

    if done:
        fig.text(0.63, 0.86, "Edit submitted by the agent", color=INK, fontsize=13, fontweight="bold")
        fig.text(0.63, 0.815, f"{len(d)} of 110,107 connections changed ({100 * len(d) / 110107:.2f}%)", color=DIM, fontsize=10)
        fig.text(0.63, 0.135, "On unseen trials: smell A  +0.84 → −0.71", color=COL["A"], fontsize=10.5, fontweight="bold")
        fig.text(0.63, 0.105, "Other smells changed by 0.12 at most.\nRandom edits of the same size did not work.", color=DIM, fontsize=9, linespacing=1.4, va="top")
    else:
        fig.text(0.63, 0.86, f"Test simulation {k + 1} of {len(STEPS)}", color=INK, fontsize=13, fontweight="bold")
        fig.text(0.63, 0.815, f"{len(d)} of 110,107 connections changed ({100 * len(d) / 110107:.2f}%)", color=DIM, fontsize=10)
        fig.text(0.63, 0.135, "Each step is an edit the agent chose\nafter seeing the previous result.", color=DIM, fontsize=9, linespacing=1.4, va="top")
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    if f % 20 == 0:
        print("frame", f, "of", total, flush=True)

pal = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in frames]
q[0].save(f"{OUT}/brain_edit.gif", save_all=True, append_images=q[1:], duration=85, loop=0, optimize=True)
frames[len(STEPS) * n_hold + 3].save(f"{OUT}/brain_edit_final.png")
frames[2 * n_hold + 4].save(f"{OUT}/brain_edit_step3.png")
print("gif written", os.path.getsize(f"{OUT}/brain_edit.gif") / 1e6, "MB", len(frames), "frames")
