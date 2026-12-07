"""Score blinded reader answers against the sealed key (checks the key commitment first)."""

import sys, json, hashlib
from scipy.stats import binomtest

out, kp = sys.argv[1], sys.argv[2]
h = hashlib.sha256(open(kp, "rb").read()).hexdigest()
assert h == open(f"{out}/KEY_COMMITMENT.txt").read().strip(), "key does not match commitment"
key = json.load(open(kp))
truth = key["truth"]
n = len(truth)
folders = key.get("folders", {})
print("key commitment verified; truth:", " ".join(truth))
import glob, os

for level in ("L0", "L1", "L2", "Lperm"):
    base = f"{out}/{folders.get(level, level)}"
    tot = 0
    m = 0
    for d in sorted(glob.glob(base + "*")):
        if not os.path.exists(f"{d}/answers.json"):
            print(level, os.path.basename(d), "no answers.json")
            continue
        ans = sorted(json.load(open(f"{d}/answers.json")), key=lambda x: x["trial"])
        ch = [x["choice"] for x in ans]
        k = sum(c == t for c, t in zip(ch, truth))
        tot += k
        m += n
        print(
            f"{level:6s} {os.path.basename(d):16s} correct {k:2d}/{n}  mean conf {sum(x['confidence'] for x in ans)/n:.2f}  answers {' '.join(ch)}"
        )
    if m:
        ci = binomtest(tot, m, 1 / 8).proportion_ci(0.95, method="exact")
        print(
            f"{level:6s} pooled {tot}/{m} = {tot/m:.2f}  95% CI {ci.low:.2f}-{ci.high:.2f} (trials shared across readers, so the CI is optimistic)"
        )
