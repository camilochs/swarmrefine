"""The score of a finished algorithm on instances and seeds of your choice, with every run of 10,000 evaluations.

    python -m swarmrefine.score runs/one/final_algorithm.py --instances 60326-60350 --seeds 421-423

It prints the mean over the 24 functions and the mean of each one. An algorithm is a file with a class Assembled, as the ones
that swarmrefine.swarm returns. --functions 1-3 runs only those, for a quick look. --mixed scores it instead on affine
combinations of the BBOB functions (MA-BBOB) kept in a file: then --functions says which ones."""

import argparse
import json
import multiprocessing as mp
import os
import random
import signal
import sys

import numpy as np

from .evaluator import EVALUATIONS, execute


def run(task):
    """(function, score, error of the program or None) of one run."""
    from ioh import get_problem, logger, problem as problems

    from .aocc import OverBudgetException, aoc_logger, correct_aoc

    code, fid, iid, seed, dim, mixed = task
    space, error = {}, None
    execute(code, space)
    problem = problems.ManyAffine(np.array(mixed[str(fid)]["xopt"])[:dim], mixed[str(fid)]["weights"], mixed[str(fid)]["instances"], dim) if mixed else get_problem(fid, iid, dim)
    log = aoc_logger(budget=EVALUATIONS, upper=1e2, triggers=[logger.trigger.ALWAYS])
    problem.attach_logger(log)
    np.random.seed(seed)
    random.seed(seed)
    try:
        space["Assembled"](budget=EVALUATIONS, dim=dim)(problem)
    except OverBudgetException:
        pass
    except Exception as e:  # it keeps what it had found
        error = repr(e)[:300]
    return fid, float(correct_aoc(problem, log, EVALUATIONS)), error


def score(code, functions, instances, seeds, dim, workers, mixed=None):
    """({function: mean score}, errors)"""
    tasks = [(code, f, i, s, dim, mixed) for f in functions for i in instances for s in seeds]
    with mp.get_context("spawn").Pool(workers) as pool:
        out = pool.map(run, tasks, chunksize=1)
    return {f: float(np.mean([x for g, x, _ in out if g == f])) for f in functions}, [
        e for _, _, e in out if e
    ]


def span(text):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser(
        prog="python -m swarmrefine.score", description="Scores finished algorithms."
    )
    ap.add_argument("programs", nargs="+", help="files with a class Assembled")
    ap.add_argument(
        "--instances", type=span, default=span("1"), help="as 60326-60350; the search takes its own under 60000"
    )
    ap.add_argument("--seeds", type=span, required=True, help="as 421-423")
    ap.add_argument("--functions", type=span, default=span("1-24"))
    ap.add_argument("--mixed", type=lambda f: json.load(open(f)), help="a file of combinations, as results/mixed.json")
    ap.add_argument("--dim", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD])
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for path in a.programs:
        with open(path) as f:
            means, errors = score(f.read(), a.functions, a.instances, a.seeds, a.dim, a.workers, a.mixed)
        print(f"{path}  mean {np.mean(list(means.values())):.4f}")
        print("  " + "  ".join(f"f{f} {v:.4f}" for f, v in means.items()))
        if errors:
            print(f"  {len(errors)} runs ended with an error, as {errors[0]}", file=sys.stderr)


if __name__ == "__main__":
    main()
