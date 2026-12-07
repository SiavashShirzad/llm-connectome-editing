# AI agents can edit a simulated biological brain connectome

![An AI agent edits the mushroom-body circuit of a simulated fly brain, one test simulation at a time](docs/brain_edit.gif)

*One AI agent changing how a simulated fly brain responds to a smell. Each step is an edit the agent chose after seeing the result of the previous test simulation; no training is used. Scores are re-simulated for every candidate edit (`scripts/make_gif.py`).*

Code and results for the manuscript in `paper/manuscript.pdf`.

We built a spiking simulation from the male *Drosophila* CNS connectome (v1.0) and asked
LLM agents to (1) work out what the simulated brain is sensing, (2) repair a runaway-activity
fault, and (3) make one odor aversive, by changing connection weights directly.

## Layout

- `scripts/` – simulation, task harnesses, evaluation, figures
  - `build_network.py` – builds the signed connection table from the connectome files
  - `flysim.py` – the leaky integrate-and-fire simulation (GPU, PyTorch)
  - `odors.py` – mushroom-body circuit, odor definitions, valence readout
  - `harness.py`, `harness_repair.py` – what the agents were allowed to call
  - `make_trials.py`, `make_write_run.py`, `make_repair_run.py` – create the task folders
  - `score_reading.py`, `eval_edit.py`, `eval_repair.py` – held-out evaluation
  - `spsa_baseline.py`, `delta_rule_baseline.py` – conventional baselines
  - `repair_analysis.py` – mechanism, dose-response and control analyses
  - `make_tables.py`, `make_tex_tables.py`, `make_figures.py`, `make_fig5.py`, `make_gif.py` – tables, figures and the animation
  - `exploration/` – one-off scripts used while setting up the model
- `runs/` – one folder per agent: task text (`TASK.md`), the scripts the agent wrote
  (`step_*.py`), its submitted edit (`edit.feather`) or answers, and the evaluation outputs.
  Large input tables are not stored here; the `make_*` scripts recreate them.
- `paper/` – manuscript source, figures and tables

## Data

Download the flat connectome files (annotations, neurotransmitters, connection weights) from
<https://male-cns.janelia.org/download/> into `data/malecns_v1.0/`. Figure 5 also needs the SWC
skeletons. Then:

```
python scripts/build_network.py data/malecns_v1.0 data/derived
```

## Reproducing the results

```
cd scripts
python eval_repair.py ../runs/repair/r1/edit.feather          # repair, unseen odors
python eval_edit.py ../runs/write_v3/robust_20_r1/edit.feather # valence rewrite
python score_reading.py ../runs/read_full ../runs/read_full/KEY_revealed.json
python make_tables.py && python make_tex_tables.py && python make_figures.py && python make_fig5.py
```

Paths in the scripts point to `/hdd1/NeuroPlastic`; change them if you put the project elsewhere.
A CUDA GPU is needed (set `FLY_DEVICE`, e.g. `cuda:0`).

## Notes

- Results are about a simplified model, not a living fly.
- `runs/write_pilot` is an early pilot with a readout that we later corrected; it is kept for
  transparency and is not used in the paper.
- See `CONTRIBUTORS.md` for who did what, including the use of an AI assistant.

## License

Code is released under the MIT License (see `LICENSE`). The connectome data are from the FlyEM male CNS project (CC-BY).
