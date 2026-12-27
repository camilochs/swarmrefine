"""The final algorithms of the comparison of systems on 100 combinations of the BBOB functions (results/mixed.json).

    python results/mixed.py check       the scorer gives the stored score, a program at the optimum scores 1, and the time of a run
    python results/mixed.py 0 8 out     the first of eight parts, to out; it prints no score"""

import csv
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmrefine.score import score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS, FUNCTIONS = (424, 425), range(100, 200)


def main():
    code = json.load(gzip.open(os.path.join(HERE, "programs.json.gz"), "rt"))
    mixed = json.load(open(os.path.join(HERE, "mixed.json")))
    rows = list(csv.DictReader(open(os.path.join(HERE, "scores.csv"))))
    systems = [r for r in rows if r["experiment"] == "systems"]
    n = os.cpu_count()
    if sys.argv[1] == "check":
        for r in (systems[0], systems[-1]):
            v, _ = score(code[r["program"]], [1, 9], range(60326, 60351), range(421, 424), 5, n)
            assert all(abs(v[f] - float(r[f"f{f}"])) < 6e-5 for f in v), (r["system"], v, r["f1"], r["f9"])
        best = "class Assembled:\n    def __init__(s, budget, dim): pass\n    def __call__(s, func): func(np.array(X[str(FID)]))\n"
        for f in (100, 142, 199):
            there = "import numpy as np\n" + best.replace("X[str(FID)]", repr(mixed[str(f)]["xopt"][:5]))
            v, e = score(there, [f], [1], [424], 5, n, mixed)
            assert v[f] > 0.999 and not e, (f, v, e)
        other = next(r for r in rows if r["experiment"] == "agents" and r["agents"] == "18")
        t = time.time()
        score(code[other["program"]], FUNCTIONS, [1], [424], 5, n, mixed)
        print(f"checks passed; 100 runs in {time.time() - t:.0f} s on {n} cores", flush=True)
        return
    part, parts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    with open(out, "w") as h:
        for r in systems[part::parts]:
            x = {k: r[k] for k in ("system", "agents", "run", "program")}
            for s in SEEDS:
                v, errors = score(code[r["program"]], FUNCTIONS, [1], [s], 5, n, mixed)
                h.write(json.dumps(dict(x, seed=s, errors=errors, scores=[v[f] for f in FUNCTIONS])) + "\n")
                h.flush()
            print("one more", flush=True)


if __name__ == "__main__":
    main()
