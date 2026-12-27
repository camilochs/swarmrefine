"""Writes one of the scored programs, or lists them.

    python results/program.py systems SwarmRefine 520 > a.py
    python results/program.py systems

The columns of scores.csv say on which instances and seeds it was scored, so the score can be computed again with
swarmrefine.score. A number of agents or of calls after the run takes the program of that row: 520 5, or 520 72 25."""

import csv
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(experiment, system=None, run=None, agents=None, calls=None):
    with open(os.path.join(HERE, "scores.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] == experiment]
    if system:
        wanted = dict(system=system, run=run, agents=agents, calls=calls)
        rows = [r for r in rows if all(v is None or r[k] == v for k, v in wanted.items())]
    if run and rows:
        r = rows[0]
        with gzip.open(os.path.join(HERE, "programs.json.gz"), "rt") as f:
            print(json.load(f)[r["program"]])
        print({k: r[k] for k in list(r)[:9]}, file=sys.stderr)
        return
    for r in sorted({(r["system"], r["agents"], r["calls"], r["dim"]) for r in rows}):
        runs = [x["run"] for x in rows if (x["system"], x["agents"], x["calls"], x["dim"]) == r]
        print(f"{r[0]:50s} agents {r[1]:3s} calls {r[2]:4s} {r[3]:>2s} D   runs", *runs)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:])
