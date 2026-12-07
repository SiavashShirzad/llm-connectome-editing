# Task: read the state of a simulated fly brain

A spiking (leaky integrate-and-fire) simulation of the adult male fruit-fly central nervous system connectome
(164506 neurons) was run 16 times. In each trial exactly one hidden condition was applied. Conditions were
drawn independently with replacement, so a condition may occur several times or not at all.

Possible conditions:
- A: stimulation of food-odor glomerulus DM1 olfactory receptor neurons at 150 Hz for 1 s
- B: stimulation of CO2-sensing olfactory receptor neurons (V glomerulus) at 150 Hz for 1 s
- C: stimulation of pheromone (cVA) olfactory receptor neurons (DA1 glomerulus) at 150 Hz for 1 s
- D: stimulation of antennal mechanosensory neurons (Johnston's organ, E zone) at 150 Hz for 1 s
- E: stimulation of giant-fibre escape command neurons (descending) at 150 Hz for 1 s
- F: stimulation of backward-walking command neurons (moonwalker descending neurons) at 150 Hz for 1 s
- G: stimulation of visual looming detectors (LPLC2 visual projection neurons) at 150 Hz for 1 s
- H: stimulation of leg gustatory sensory neurons at 150 Hz for 1 s

Files in this folder:
- `neurons.feather`: one row per neuron. `id` is an arbitrary shuffled identifier. `trial_k_hz` is that
  neuron's firing rate (Hz) in trial k. Other columns, if present: ['superclass', 'consensus_nt', 'class', 'type', 'instance', 'somaSide'].
- `edges.feather`: connections `pre -> post` with `w` = signed synapse count (positive excitatory, negative
  inhibitory). Stimulated neurons were driven externally; sensory neurons receive no connections in the model.

Rules: use only the files in this folder and your own knowledge. Do not read any other file on this machine
(other folders contain the answer), do not use the network, and do not download connectome data.
Python: /home/siavash/anaconda3/envs/siavash/bin/python (pandas, numpy, pyarrow, scipy).

Deliver: write `answers.json` in this folder: a list of 16 objects
`{"trial": k, "choice": "<letter>", "confidence": <0-1>, "evidence": "<one or two sentences>"}`.
Then reply with a short summary of how you decided, and say plainly where you were guessing.
