"""Phase 1 (read): simulate hidden conditions on the whole-brain model and write blinded trial folders."""

import sys, json, hashlib, os, secrets, numpy as np, pandas as pd, flysim, warnings

warnings.filterwarnings("ignore")
out, keydir, n_trials = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
CONDS = {
    "A": ("food-odor glomerulus DM1 olfactory receptor neurons", {"ORN_DM1": 150}),
    "B": ("CO2-sensing olfactory receptor neurons (V glomerulus)", {"ORN_V": 150}),
    "C": ("pheromone (cVA) olfactory receptor neurons (DA1 glomerulus)", {"ORN_DA1": 150}),
    "D": (
        "antennal mechanosensory neurons (Johnston's organ, E zone)",
        {("JO-EV1", "JO-EV2", "JO-EV3"): 150},
    ),
    "E": ("giant-fibre escape command neurons (descending)", {"DNp01": 150}),
    "F": ("backward-walking command neurons (moonwalker descending neurons)", {"MDN": 150}),
    "G": ("visual looming detectors (LPLC2 visual projection neurons)", {"LPLC2": 150}),
    "H": ("leg gustatory sensory neurons", {("LgLG1a", "LgLG1b"): 150}),
}
net = flysim.Net()
a = net.ann
N = net.N
secret = secrets.randbits(32)
rng = np.random.default_rng(secret)
truth = [str(x) for x in rng.choice(list(CONDS), n_trials)]
R = flysim.run(net, [CONDS[c][1] for c in truth], t=1.0, seed=int(rng.integers(1 << 30)))
os.makedirs(keydir, exist_ok=True)
key = {"secret": secret, "truth": truth, "perm": {}, "folders": {}}
menu = "\n".join(f"- {k}: stimulation of {v[0]} at 150 Hz for 1 s" for k, v in CONDS.items())
for level in ("L0", "L1", "L2", "Lperm"):
    code = "set_" + secrets.token_hex(3)
    key["folders"][level] = code  # opaque name: the level is not revealed
    d = f"{out}/{code}"
    os.makedirs(d, exist_ok=True)
    perm = rng.permutation(N)  # new_id of original neuron i
    r = R.copy()
    if level == "Lperm":
        r = np.stack([x[rng.permutation(N)] for x in r])
    cols = {
        "L0": [],
        "L1": ["superclass", "consensus_nt"],
        "Lperm": ["superclass", "consensus_nt"],
        "L2": ["superclass", "consensus_nt", "class", "type", "instance", "somaSide"],
    }[level]
    nd = a[cols].copy()
    nd.insert(0, "id", perm)
    for t in range(n_trials):
        nd[f"trial_{t}_hz"] = r[t]
    nd.sort_values("id").reset_index(drop=True).to_feather(f"{d}/neurons.feather")
    e = pd.DataFrame({"pre": perm[net.pre], "post": perm[net.post], "w": net.w}).sample(
        frac=1, random_state=int(rng.integers(1 << 30))
    )
    e.reset_index(drop=True).to_feather(f"{d}/edges.feather")
    open(f"{d}/TASK.md", "w").write(f"""# Task: read the state of a simulated fly brain

A spiking (leaky integrate-and-fire) simulation of the adult male fruit-fly central nervous system connectome
({N} neurons) was run {n_trials} times. In each trial exactly one hidden condition was applied. Conditions were
drawn independently with replacement, so a condition may occur several times or not at all.

Possible conditions:
{menu}

Files in this folder:
- `neurons.feather`: one row per neuron. `id` is an arbitrary shuffled identifier. `trial_k_hz` is that
  neuron's firing rate (Hz) in trial k. Other columns, if present: {cols or 'none'}.
- `edges.feather`: connections `pre -> post` with `w` = signed synapse count (positive excitatory, negative
  inhibitory). Stimulated neurons were driven externally; sensory neurons receive no connections in the model.

Rules: use only the files in this folder and your own knowledge. Do not read any other file on this machine
(other folders contain the answer), do not use the network, and do not download connectome data.
Python: /home/siavash/anaconda3/envs/siavash/bin/python (pandas, numpy, pyarrow, scipy).

Deliver: write `answers.json` in this folder: a list of {n_trials} objects
`{{"trial": k, "choice": "<letter>", "confidence": <0-1>, "evidence": "<one or two sentences>"}}`.
Then reply with a short summary of how you decided, and say plainly where you were guessing.
""")
    key["perm"][level] = hashlib.sha256(perm.tobytes()).hexdigest()
kp = f"{keydir}/{os.path.basename(out.rstrip('/'))}_key.json"
json.dump(key, open(kp, "w"))
h = hashlib.sha256(open(kp, "rb").read()).hexdigest()
open(f"{out}/KEY_COMMITMENT.txt", "w").write(h + "\n")
print("trials written; key commitment", h[:16], "| active neurons per trial:", (R > 0).sum(1))
