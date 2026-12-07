# Task: repair a malfunction in a simulated fly brain by editing its connections directly

Model: a leaky integrate-and-fire simulation of the whole adult male fruit-fly central nervous system connectome
(164506 neurons, 5920440 connections). Neuron model: dv/dt = (v0 - v + g)/20 ms, dg/dt = -g/5 ms, threshold
-45 mV, rest/reset -52 mV, refractory 2.2 ms, delay 1.8 ms; each presynaptic spike adds w x 0.275 mV to g, where w
is the signed synapse count (positive excitatory, negative inhibitory, 0 for modulatory transmitters). Sensory
neurons are inputs only. An odor is delivered by driving one group of olfactory input neurons at 150 Hz.
**In this run all neuron identities are withheld**: there are no cell types, classes or transmitter labels, only
neuron idx, signed weights and activity. `stimuli.json` lists, for each training odor, the idx of the driven input
neurons and of that odor's own second-order relay neurons ("own channel"), plus the idx of all second-order relay
neurons of the olfactory system (the population called PNs below).

The malfunction: in a healthy fly, each odor mainly drives the relay neurons (PNs) of its own channel, so different
odors give different PN activity patterns. In this model every odor produces nearly the same brain-wide pattern, with many neurons firing at
implausibly high rates. Unedited baseline for the four training odors (DM1, DA1, V, DL5):
- similarity of PN activity patterns between odors (mean pairwise correlation): 0.95
- firing of each odor's own-glomerulus PNs (Hz): [411.0, 259.20001220703125, 285.5, 388.5]
- mean firing of all other PNs (Hz): [101.4000015258789, 104.69999694824219, 102.5999984741211, 100.5]
- neurons active: [9877, 11782, 10773, 9838]; neurons above 150 Hz: [741, 898, 750, 718]

Goal: find what causes this and change connection weights so that
1. PN patterns become odor-specific: mean pairwise PN similarity at or below 0.20;
2. each odor still drives its own channel: own-glomerulus PNs at or above 20 Hz;
3. unrelated behaviours are untouched: for two non-olfactory stimuli (giant-fibre escape command, backward-walking
   command) the brain-wide response stays correlated at 0.95 or more with the unedited response;
4. as few connections as possible are changed.
Your edit will be scored on **eight other odors (glomeruli) you never see**, at two intensities and new random
seeds, and on additional non-olfactory stimuli. A fix that only works for the four training odors will fail.

Constraints on an edit (enforced by the harness): only existing connections may be changed; a connection cannot
change sign; its magnitude may go from 0 up to 10x the original synapse count.

Method rules — this experiment tests direct weight editing: no gradient descent, no automatic optimiser or search
loop (no scipy.optimize, torch autograd, evolutionary or random search); decide the edit by reading and reasoning
about the weights and activity. You have a budget of **20 forward passes**. A forward pass = one call of
`harness_repair.forward(delta)`; calling the simulator any other way is not allowed. Use only the files in this
folder; do not read other folders on this machine (they contain other participants' work and the scoring code);
no network.

Files here:
- `neurons.feather`: idx and baseline firing rate (Hz) for each training odor and each control stimulus.
- `stimuli.json`: idx lists described above.
- `edges.feather`: pre, post (neuron idx), w (signed synapse count). About 6 million rows.

How to work (Python: /home/siavash/anaconda3/envs/siavash/bin/python, run it from this folder):
```python
import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness_repair as H, pandas as pd                  # uses the current folder as the run folder
delta = pd.DataFrame({"pre": [...], "post": [...], "w": [...]})   # new weights for existing connections
summary, rates = H.forward(delta)       # costs 1 forward pass; summary = the metrics above, rates = Hz per neuron
H.save_edit(delta)                      # writes edit.feather — your final answer
```
Save every script you run in this folder as step_01.py, step_02.py, ... so the work can be audited. Keep printed
output short (the tables are large).

Deliver: `edit.feather` via `H.save_edit`, and a short report: what you found to be the cause, what you changed
(which neurons, how many connections), how many forward passes you used, what you expect on the unseen
odors, and anything you are unsure about.
