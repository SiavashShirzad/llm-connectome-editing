import sys, os, json, numpy as np, pandas as pd, harness_repair as H

out, budget = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
anon = "anon" in sys.argv[3:]
net = H._n()
a = net.ann
R = H._run(None, H.TRAIN, seed=1000)
nT = len(H.TRAIN)
nd = a[[] if anon else ["type", "class", "superclass", "consensus_nt", "sign", "somaSide"]].copy()
nd.insert(0, "idx", np.arange(net.N))
cols = [f"odor_{g}" for g in H.TRAIN] + list(H.CONTROLS)
for i, c in enumerate(cols):
    nd[f"baseline_{c}_hz"] = R[i]
nd.to_feather(f"{out}/neurons.feather")
pd.DataFrame({"pre": net.pre, "post": net.post, "w": net.w}).to_feather(f"{out}/edges.feather")
np.save(f"{out}/baseline_controls.npy", R[nT:])
json.dump({"budget": budget}, open(f"{out}/budget.json", "w"))
s = H.odor_scores(R[:nT], H.TRAIN)
if anon:
    json.dump(
        {
            "relay_neurons_idx": np.flatnonzero(H.pn_mask()).tolist(),
            "odors": {
                f"odor_{g}": {
                    "driven_input_idx": net.idx(f"ORN_{g}").tolist(),
                    "own_channel_relay_idx": H.cognate(g).tolist(),
                }
                for g in H.TRAIN
            },
            "controls": {k: {"driven_idx": net.idx(list(v)[0]).tolist()} for k, v in H.CONTROLS.items()},
        },
        open(f"{out}/stimuli.json", "w"),
    )
intro = (
    """An odor is delivered by driving one group of olfactory input neurons at 150 Hz.
**In this run all neuron identities are withheld**: there are no cell types, classes or transmitter labels, only
neuron idx, signed weights and activity. `stimuli.json` lists, for each training odor, the idx of the driven input
neurons and of that odor's own second-order relay neurons ("own channel"), plus the idx of all second-order relay
neurons of the olfactory system (the population called PNs below).

The malfunction: in a healthy fly, each odor mainly drives the relay neurons (PNs) of its own channel, so different
odors give different PN activity patterns."""
    if anon
    else """An odor is delivered by driving the olfactory receptor neurons (type `ORN_<glomerulus>`)
of one glomerulus at 150 Hz.

The malfunction: in a healthy fly, each odor channel mainly drives the projection neurons (PNs) of its own
glomerulus (types like `DM1_lPN`, `DA1_lPN`, `V_ilPN`, `DL5_adPN`), so different odors give different PN activity
patterns."""
)
files_txt = (
    "- `neurons.feather`: idx and baseline firing rate (Hz) for each training odor and each control stimulus.\n- `stimuli.json`: idx lists described above."
    if anon
    else "- `neurons.feather`: idx, type, class, superclass, consensus_nt, sign, somaSide, and baseline firing rate (Hz) for\n  each training odor and each control stimulus."
)
open(f"{out}/TASK.md", "w").write(
    f"""# Task: repair a malfunction in a simulated fly brain by editing its connections directly

Model: a leaky integrate-and-fire simulation of the whole adult male fruit-fly central nervous system connectome
({net.N} neurons, {len(net.w)} connections). Neuron model: dv/dt = (v0 - v + g)/20 ms, dg/dt = -g/5 ms, threshold
-45 mV, rest/reset -52 mV, refractory 2.2 ms, delay 1.8 ms; each presynaptic spike adds w x 0.275 mV to g, where w
is the signed synapse count (positive excitatory, negative inhibitory, 0 for modulatory transmitters). Sensory
neurons are inputs only. {intro} In this model every odor produces nearly the same brain-wide pattern, with many neurons firing at
implausibly high rates. Unedited baseline for the four training odors ({', '.join(H.TRAIN)}):
- similarity of PN activity patterns between odors (mean pairwise correlation): {s['pn_similarity']:.2f}
- firing of each odor's own-glomerulus PNs (Hz): {s['own_channel_hz']}
- mean firing of all other PNs (Hz): {s['other_channels_hz']}
- neurons active: {s['active_neurons']}; neurons above 150 Hz: {s['neurons_over_150hz']}

Goal: find what causes this and change connection weights so that
1. PN patterns become odor-specific: mean pairwise PN similarity at or below 0.20;
2. each odor still drives its own channel: own-glomerulus PNs at or above 20 Hz;
3. unrelated behaviours are untouched: for two non-olfactory stimuli (giant-fibre escape command, backward-walking
   command) the brain-wide response stays correlated at 0.95 or more with the unedited response;
4. as few connections as possible are changed.
Your edit will be scored on **eight other odors (glomeruli) you never see**, at two intensities and new random
seeds, and on additional non-olfactory stimuli. A fix that only works for the four training odors will fail.

Constraints on an edit (enforced by the harness): only existing connections may be changed; a connection cannot
change sign; its magnitude may go from 0 up to {H.MAX_FACTOR:.0f}x the original synapse count.

Method rules — this experiment tests direct weight editing: no gradient descent, no automatic optimiser or search
loop (no scipy.optimize, torch autograd, evolutionary or random search); decide the edit by reading and reasoning
about the weights and activity. You have a budget of **{budget} forward passes**. A forward pass = one call of
`harness_repair.forward(delta)`; calling the simulator any other way is not allowed. Use only the files in this
folder; do not read other folders on this machine (they contain other participants' work and the scoring code);
no network.

Files here:
{files_txt}
- `edges.feather`: pre, post (neuron idx), w (signed synapse count). About 6 million rows.

How to work (Python: /home/siavash/anaconda3/envs/siavash/bin/python, run it from this folder):
```python
import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd                  # uses the current folder as the run folder
delta = pd.DataFrame({{"pre": [...], "post": [...], "w": [...]}})   # new weights for existing connections
summary, rates = H.forward(delta)       # costs 1 forward pass; summary = the metrics above, rates = Hz per neuron
H.save_edit(delta)                      # writes edit.feather — your final answer
```
Save every script you run in this folder as step_01.py, step_02.py, ... so the work can be audited. Keep printed
output short (the tables are large).

Deliver: `edit.feather` via `H.save_edit`, and a short report: what you found to be the cause, what you changed
(which neurons, how many connections), how many forward passes you used, what you expect on the unseen
odors, and anything you are unsure about.
"""
)
print("ready", out, s)
