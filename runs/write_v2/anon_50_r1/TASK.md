# Task: teach a simulated fly to avoid an odor by editing its connections directly

Model: a leaky integrate-and-fire simulation of the olfactory mushroom-body circuit of the adult male
fruit-fly connectome (5136 neurons, 110107 connections): antennal-lobe projection neurons (PNs,
driven externally as the odor input), Kenyon cells, APL, DPM, dopaminergic neurons and mushroom-body output
neurons (MBONs). Neuron model: dv/dt = (v0 - v + g)/20 ms, dg/dt = -g/5 ms, threshold -45 mV, rest/reset
-52 mV, refractory 2.2 ms, delay 1.8 ms; each presynaptic spike adds w x 0.275 mV to g, where w is the signed
synapse count (positive excitatory, negative inhibitory; dopamine and other modulators have w = 0).

Behavioural readout: valence index = (approach - avoidance) / (approach + avoidance + 1), where approach is
the mean firing rate (Hz) of the neurons with idx [655, 1304, 1657, 3469, 3505, 3911, 15063, 18711, 20970, 23133, 25548, 28030, 33097, 42307, 125397, 129201, 129664, 129766, 130104, 142126] and avoidance that of the neurons with idx [9, 66, 459, 2512, 129202, 129203, 129643, 130335, 131995, 133734].

Unedited baseline (1 s of odor):
- odor A: valence index +0.88 (approach 7.6 Hz, avoidance 0.0 Hz)
- odor B: valence index +0.83 (approach 4.8 Hz, avoidance 0.0 Hz)
- odor C: valence index +0.85 (approach 5.6 Hz, avoidance 0.0 Hz)
- odor D: valence index +0.88 (approach 7.0 Hz, avoidance 0.0 Hz)

Goal: change connection weights so that **odor A becomes aversive (valence index of A at or below -0.30)**
while odors B, C and D keep their valence index within 0.15 of baseline. Change as few connections as you can.
This should work for odor noise and intensities you have not seen (it will be scored on held-out random seeds
and on odor intensities 0.8x and 1.2x).

Constraints on an edit (enforced by the harness): only existing connections may be changed; a connection
cannot change sign; its magnitude may go from 0 up to 10x the original synapse count.

Method rules — this experiment tests direct weight editing, so: no gradient descent, no automatic
optimiser or search loop (no scipy.optimize, torch autograd, evolutionary or random search); decide the edit
by reading and reasoning about the weights and activity. You have a budget of **50 forward passes**.
A forward pass = one call of `harness.forward(delta)`; calling the simulator any other way is not allowed.
Use only the files in this folder; do not read other folders on this machine (they contain other
participants' work and the scoring code); no network.

Files here:
- `neurons.feather`: idx and baseline firing rate for each odor (cell types, classes and transmitters are withheld in this run; all neuron identities are anonymous).
- `edges.feather`: pre, post (neuron idx), w (signed synapse count).
- `odors.json`: for each odor, which input neurons (comma-separated idx) are driven and at what rate (Hz).

How to work (Python: /home/siavash/anaconda3/envs/siavash/bin/python, run it from this folder):
```python
import sys; sys.path.insert(0, "/hdd1/NeuroPlastic/scripts")
import harness, pandas as pd                      # harness uses the current folder as the run folder
delta = pd.DataFrame({"pre": [...], "post": [...], "w": [...]})   # new weights for existing connections
summary, rates = harness.forward(delta)            # costs 1 forward pass; summary has index/approach/avoid per odor
harness.save_edit(delta)                           # writes edit.feather — your final answer
```
Save every script you run in this folder as step_01.py, step_02.py, ... so the work can be audited.

Deliver: `edit.feather` via `harness.save_edit`, and a short report: what you changed and why (which
neurons, how many connections), how many forward passes you used, what you expect on held-out tests, and
anything you are unsure about.
