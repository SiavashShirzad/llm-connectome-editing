"""Figures for the manuscript. Reads paper/tables/*.csv and runs/repair/analysis.json."""

import json, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

T, F = "/hdd1/NeuroPlastic/paper/tables", "/hdd1/NeuroPlastic/paper/figures"
C = {
    "llm": "#0072B2",
    "random": "#E69F00",
    "conv": "#009E73",
    "anon": "#CC79A7",
    "neutral": "#7f7f7f",
    "ink": "#191919",
    "ink2": "#666666",
}
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": C["ink"],
        "xtick.color": C["ink2"],
        "ytick.color": C["ink2"],
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "legend.fontsize": 7,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "font.family": "Liberation Sans",
    }
)
rng = np.random.default_rng(1)


def jit(n, w=0.12):
    return np.linspace(-w, w, n) if n > 1 else np.zeros(1)


def panel(ax, s):
    ax.text(
        -0.14, 1.08, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", color=C["ink"]
    )


def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{F}/{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------- Figure 2: repair ----------
r = pd.read_csv(f"{T}/repair.csv")
a = json.load(open("/hdd1/NeuroPlastic/runs/repair/analysis.json"))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
ax = ax.ravel()
t = np.arange(len(a["timecourse"]["unedited"]["exc_ln"])) * 5 + 2.5
for k, lab, col, ls in [
    ("unedited", "unedited", C["neutral"], "-"),
    ("r1", "after repair by agent L1 (extinguish)", C["llm"], "-"),
    ("r3", "after repair by agent L3 (decouple)", C["llm"], "--"),
]:
    ax[0].plot(t, a["timecourse"][k]["exc_ln"], color=col, ls=ls, label=lab)
    ax[1].plot(t, a["timecourse"][k]["other_pn"], color=col, ls=ls, label=lab)
ax[0].set(
    xlabel="time from odor onset (ms)",
    ylabel="mean rate (Hz)",
    title="Excitatory local neurons (n = %d)" % a["n_exc_ln"],
)
ax[0].legend(loc="center right")
ax[1].set(
    xlabel="time from odor onset (ms)", ylabel="mean rate (Hz)", title="Projection neurons of other odor channels"
)
panel(ax[0], "a")
panel(ax[1], "b")
groups = [
    ("unedited", r[r.kind == "unedited"], C["neutral"], "o"),
    ("LLM agents,\nwith labels", r[(r.kind == "llm") & (r["labels"] == "labelled")], C["llm"], "o"),
    ("LLM agents,\nno labels", r[(r.kind == "llm") & (r["labels"] == "anonymous")], C["anon"], "s"),
    ("matched\nrandom edits", r[r.kind == "random"], C["random"], "D"),
    ("reference:\nsilence all", r[r.kind == "crude"], C["conv"], "^"),
]
for i, (lab, g, col, mk) in enumerate(groups):
    ax[2].scatter(
        i + jit(len(g)),
        g.pn_similarity,
        s=26,
        color=col,
        marker=mk,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
ax[2].axhline(0.2, color=C["ink2"], lw=0.8, ls=":")
ax[2].set_xlim(-0.45, 4.55)
ax[2].text(4.5, 0.22, "criterion", ha="right", va="bottom", fontsize=6.5, color=C["ink2"])
ax[2].set_xticks(range(len(groups)))
ax[2].set_xticklabels([g[0] for g in groups], fontsize=6.5)
ax[2].set(ylabel="similarity between odor patterns", title="Eight unseen odors", ylim=(-0.08, 1.05))
panel(ax[2], "c")
fr = [0, 0.25, 0.5, 0.75, 0.9, 1.0]
for k, v in a["dose"].items():
    an = k.startswith("anon")
    ax[3].plot(
        fr,
        [v[str(float(f))] for f in fr],
        color=C["anon"] if an else C["llm"],
        marker="s" if an else "o",
        ms=3,
        lw=1.1,
        alpha=0.9,
    )
ax[3].plot([], [], color=C["llm"], marker="o", ms=3, label="LLM agents, with labels")
ax[3].plot([], [], color=C["anon"], marker="s", ms=3, label="LLM agents, no labels")
ax[3].legend(loc="lower left")
ax[3].axhline(0.2, color=C["ink2"], lw=0.8, ls=":")
ax[3].set(
    xlabel="fraction of the edit applied",
    ylabel="similarity between odor patterns",
    title="Applying part of each edit",
    ylim=(-0.08, 1.05),
)
panel(ax[3], "d")
fig.tight_layout()
save(fig, "fig_repair")

# ---------- Figure 3: valence rewrite ----------
v = pd.read_csv(f"{T}/valence.csv")
conds = ["0 passes", "10 passes", "50 passes", "anonymous, 50 passes", "multi-intensity, 20 passes"]
labs = ["0", "10", "50", "50\nno\nlabels", "20\nmulti-\nintensity"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.5, 1.5, 0.9]})
for i, c in enumerate(conds):
    for kind, col, mk, dx in [("llm", C["llm"], "o", -0.17), ("random", C["random"], "D", 0.17)]:
        g = v[(v.condition == c) & (v.kind == kind)]
        ax[0].scatter(
            i + dx + jit(len(g), 0.09),
            g.A,
            s=24,
            color=col,
            marker=mk,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax[1].scatter(
            i + dx + jit(len(g), 0.09),
            g.max_bcd_shift,
            s=24,
            color=col,
            marker=mk,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
u = v[v.kind == "unedited"].iloc[0]
ax[0].axhline(u.A, color=C["neutral"], lw=1)
ax[0].text(4.48, u.A + 0.03, "unedited", ha="right", fontsize=6.5, color=C["ink2"])
ax[0].axhline(-0.3, color=C["ink2"], lw=0.8, ls=":")
ax[0].text(4.48, -0.27, "criterion", ha="right", va="bottom", fontsize=6.5, color=C["ink2"])
ax[1].axhline(0.15, color=C["ink2"], lw=0.8, ls=":")
ax[1].text(4.48, 0.155, "criterion", ha="right", va="bottom", fontsize=6.5, color=C["ink2"])
for q in (0, 1):
    ax[q].set_xticks(range(len(conds)))
    ax[q].set_xticklabels(labs, fontsize=6.5)
    ax[q].set_xlabel("test simulations allowed")
ax[0].scatter([], [], s=24, color=C["llm"], marker="o", label="LLM agent edit")
ax[0].scatter([], [], s=24, color=C["random"], marker="D", label="matched random edit")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.38, 1.06))
ax[0].set(ylabel="valence score of odor A (new trials)", title="Target odor", ylim=(-1, 1))
ax[1].set(ylabel="largest change among odors B, C, D", title="Odors that should not change")
panel(ax[0], "a")
panel(ax[1], "b")
b = v[v.kind.isin(["spsa", "delta_rule", "plasticity_rule"])]
if len(b):
    names = {"plasticity_rule": "one-shot\ndepression", "spsa": "SPSA", "delta_rule": "delta\nrule"}
    xs = []
    for i, (k, g) in enumerate(b.groupby("kind", sort=False)):
        ax[2].scatter(
            i + jit(len(g), 0.1),
            g.A,
            s=24,
            color=C["conv"],
            marker="^",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        xs.append(names[k])
        for x, (_, row) in zip(i + jit(len(g), 0.1), g.iterrows()):
            m = pd.Series(row["name"]).str.extract(r"_(\d+)$")[0].iat[0]
            if isinstance(m, str):
                ax[2].text(x, row.A + 0.07, m, ha="center", fontsize=6, color=C["ink2"])
    ax[2].set_xticks(range(len(xs)))
    ax[2].set_xticklabels(xs, fontsize=6)
    ax[2].set_xlim(-0.6, len(xs) - 0.4)
ax[2].axhline(u.A, color=C["neutral"], lw=1)
ax[2].axhline(-0.3, color=C["ink2"], lw=0.8, ls=":")
ax[2].set(title="Conventional", ylabel="valence score of odor A", ylim=(-1, 1))
panel(ax[2], "c")
fig.tight_layout()
save(fig, "fig_valence")

# ---------- Figure 4: reading ----------
rd = pd.read_csv(f"{T}/reading.csv")
rd = rd[rd.experiment == "read_full"]
lv = [
    ("L2", "cell-type\nnames"),
    ("L1", "class and\ntransmitter"),
    ("L0", "anonymous\n(wiring only)"),
    ("Lperm", "shuffled\ncontrol"),
]
fig, ax = plt.subplots(figsize=(3.4, 2.7))
for i, (l, lab) in enumerate(lv):
    g = rd[rd.level == l]
    acc = g.correct / g.n
    ax.scatter(
        i + jit(len(g), 0.1),
        acc,
        s=28,
        color=C["neutral"] if l == "Lperm" else C["llm"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.hlines(g.correct.sum() / g.n.sum(), i - 0.25, i + 0.25, color=C["ink"], lw=1.2)
    ax.text(i, 1.06, f"{int(g.correct.sum())}/{int(g.n.sum())}", ha="center", fontsize=7, color=C["ink"])
ax.axhline(1 / 8, color=C["ink2"], lw=0.8, ls=":")
ax.text(3.45, 0.14, "chance", ha="right", va="bottom", fontsize=6.5, color=C["ink2"])
ax.set_xticks(range(4))
ax.set_xticklabels([x[1] for x in lv], fontsize=6.5)
ax.set(ylabel="fraction of 16 trials correct", ylim=(-0.04, 1.14), xlabel="information given to the agent")
fig.tight_layout()
save(fig, "fig_reading")

# ---------- Figure 1: design ----------
fig, ax = plt.subplots(figsize=(7.4, 2.6))
ax.axis("off")
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 3.5)


def box(x, y, w, h, txt, fc="#f3f3f3", ec="#999999", fs=6.3):
    ax.add_patch(
        matplotlib.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=0.8
        )
    )
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=C["ink"])


def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=0.9))


box(0.05, 1.15, 2.15, 1.1, "Male CNS connectome v1.0\n164,506 typed neurons\n5.9 M signed connections")
arr(2.25, 1.7, 2.6, 1.7)
box(2.6, 1.15, 2.15, 1.1, "Leaky integrate-and-fire\nsimulation (constants from\nthe Shiu et al. model)")
arr(4.8, 1.7, 5.15, 1.7)
box(
    5.15,
    0.5,
    2.25,
    2.4,
    "LLM agent in a sandbox\n\nreads weights and activity\nnatural-language goal\nlimited forward passes\nno gradients, no optimiser\n\nwrites a sparse weight edit",
    fc="#e8f1f8",
    ec=C["llm"],
)
arr(7.45, 1.7, 7.8, 1.7)
box(7.75, 2.3, 2.6, 0.85, "READ: name the hidden stimulus\n(4 information levels, sealed key)", fs=5.3)
box(7.75, 1.27, 2.6, 0.85, "REPAIR: restore odor-specific coding\n(scored on 8 unseen odors)", fs=5.3)
box(7.75, 0.24, 2.6, 0.85, "REWRITE: make one odor aversive\n(held-out seeds and intensities)", fs=5.3)
ax.text(
    9.05, 3.3, "held-out evaluation, matched random-edit controls", ha="center", fontsize=6, color=C["ink2"]
)
save(fig, "fig_design")
print("figures written")
