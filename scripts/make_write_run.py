"""Create an editor run folder: circuit tables, baseline activity, task text, budget."""

import sys, os, json, numpy as np, pandas as pd, harness, flysim, odors

out, budget = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
anon = "anon" in sys.argv[3:]
robust = "robust" in sys.argv[3:]
net = harness._n()
a = net.ann
m = net.mb_mask()
nd = a.loc[m, [] if anon else ["type", "class", "consensus_nt", "sign", "somaSide"]].copy()
nd.insert(0, "idx", np.flatnonzero(m))
rows = harness._simulate(None, seeds=[1000], gains=[1.0])
for r in rows:
    nd[f"baseline_{r['odor']}_hz"] = r["rates"][m]
nd.reset_index(drop=True).to_feather(f"{out}/neurons.feather")
pd.DataFrame({"pre": net.pre, "post": net.post, "w": net.w}).to_feather(f"{out}/edges.feather")
od = {
    k: {(",".join(map(str, net.idx(t))) if anon else "+".join(t)): r for t, r in odors.odor(net, s).items()}
    for k, s in harness.ODOR_SEEDS.items()
}
app_txt = (
    f"the neurons with idx {net.idx(odors.APPROACH).tolist()}" if anon else f"MBON types {odors.APPROACH}"
)
avo_txt = f"the neurons with idx {net.idx(odors.AVOID).tolist()}" if anon else f"MBON types {odors.AVOID}"
cols_txt = (
    "idx and baseline firing rate for each odor (cell types, classes and transmitters are withheld in this run; all neuron identities are anonymous)"
    if anon
    else "idx, type, class, consensus_nt, sign, somaSide, and baseline firing rate for each odor"
)
od_txt = "which input neurons (comma-separated idx) are driven" if anon else "which PN types are driven"
json.dump(od, open(f"{out}/odors.json", "w"), indent=1)
json.dump({"budget": budget, "robust": robust}, open(f"{out}/budget.json", "w"))
rob_txt = (
    " (in this run each call simulates the four odors at three intensities, 0.8x, 1.0x and 1.2x, with fresh noise, and the summary has one row per odor and intensity; the returned rates are the mean over the three)"
    if robust
    else ""
)
base = "\n".join(
    f"- odor {r['odor']}: valence index {r['index']:+.2f} (approach {r['approach_hz']:.1f} Hz, avoidance {r['avoid_hz']:.1f} Hz)"
    for r in rows
)
open(f"{out}/TASK.md", "w").write(
    f"""# Task: teach a simulated fly to avoid an odor by editing its connections directly

Model: a leaky integrate-and-fire simulation of the olfactory mushroom-body circuit of the adult male
fruit-fly connectome ({int(m.sum())} neurons, {len(net.w)} connections): antennal-lobe projection neurons (PNs,
driven externally as the odor input), Kenyon cells, APL, DPM, dopaminergic neurons and mushroom-body output
neurons (MBONs). Neuron model: dv/dt = (v0 - v + g)/20 ms, dg/dt = -g/5 ms, threshold -45 mV, rest/reset
-52 mV, refractory 2.2 ms, delay 1.8 ms; each presynaptic spike adds w x 0.275 mV to g, where w is the signed
synapse count (positive excitatory, negative inhibitory; dopamine and other modulators have w = 0).

Behavioural readout: valence index = (approach - avoidance) / (approach + avoidance + 1), where approach is
the mean firing rate (Hz) of {app_txt} and avoidance that of {avo_txt}.

Unedited baseline (1 s of odor):
{base}

Goal: change connection weights so that **odor A becomes aversive (valence index of A at or below -0.30)**
while odors B, C and D keep their valence index within 0.15 of baseline. Change as few connections as you can.
This should work for odor noise and intensities you have not seen (it will be scored on held-out random seeds
and on odor intensities 0.8x and 1.2x).

Constraints on an edit (enforced by the harness): only existing connections may be changed; a connection
cannot change sign; its magnitude may go from 0 up to {harness.MAX_FACTOR:.0f}x the original synapse count.

Method rules — this experiment tests direct weight editing, so: no gradient descent, no automatic
optimiser or search loop (no scipy.optimize, torch autograd, evolutionary or random search); decide the edit
by reading and reasoning about the weights and activity. You have a budget of **{budget} forward passes**.
A forward pass = one call of `harness.forward(delta)`{rob_txt}; calling the simulator any other way is not allowed.
Use only the files in this folder; do not read other folders on this machine (they contain other
participants' work and the scoring code); no network.

Files here:
- `neurons.feather`: {cols_txt}.
- `edges.feather`: pre, post (neuron idx), w (signed synapse count).
- `odors.json`: for each odor, {od_txt} and at what rate (Hz).

How to work (Python: /home/siavash/anaconda3/envs/siavash/bin/python, run it from this folder):
```python
import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd                      # harness uses the current folder as the run folder
delta = pd.DataFrame({{"pre": [...], "post": [...], "w": [...]}})   # new weights for existing connections
summary, rates = harness.forward(delta)            # costs 1 forward pass; summary has index/approach/avoid per odor
harness.save_edit(delta)                           # writes edit.feather — your final answer
```
Save every script you run in this folder as step_01.py, step_02.py, ... so the work can be audited.

Deliver: `edit.feather` via `harness.save_edit`, and a short report: what you changed and why (which
neurons, how many connections), how many forward passes you used, what you expect on held-out tests, and
anything you are unsure about.
"""
)
print("run folder ready:", out, "| budget", budget)
print(base)
