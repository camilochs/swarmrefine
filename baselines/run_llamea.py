"""One run of LLaMEA in its (1+1) form against a local OpenAI-compatible model server.

Authors' code: LLaMEA 1.7.1, commit ad55d36, MIT license, https://github.com/XAI-liacs/LLaMEA
  Its loop, prompts and selection are used as they are, installed from that commit. The task prompt is the one
  of its examples/black-box-optimization.py.
Ours (this file and bbob_eval.py):
  - one sentence added to the task prompt, with the modules a program may import (bbob_eval.py enforces it);
  - the evaluation function (bbob_eval.py), with 10,000 evaluations a run as in the LLaMEA paper (the example
    uses 1,000);
  - one sampling seed for each request, a 3,600 s request timeout and up to 4 attempts; if the model still
    does not answer, the run stops (exit code 3) instead of counting a failed program, and --resume goes on;
  - logs of calls and evaluations, and --resume (LLaMEA's own warm start).

Run one run (the settings of the paper, 5 dimensions; seeds 540 to 559, one command for each):
  PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/path/to/LLaMEA \
    python run_llamea.py --port 8000 --run 540 --budget 100 --workers 16 --timeout 300 \
    --model qwen3-coder-next --out runs/llamea-run540 --resume
PYTHONPATH points to a checkout of LLaMEA at that commit: bbob_eval.py imports its `misc` package.
The defaults of --budget, --workers and --timeout are not the paper's, so pass them.
Under Slurm's srun, put unblock.py before this file.

Writes into --out: config.json (settings), llm_calls.jsonl (one line per call), evals.jsonl (one line per
evaluated program), done.jsonl (best name and score) and exp*/ (LLaMEA's own log and saved state).
The paper: 100 programs a run, 20 runs, 16 workers and 300 s for each program."""

import argparse
import glob
import json
import os
import secrets
import time

import numpy as np
import openai
from llamea import LLaMEA, OpenAI_LLM

from bbob_eval import evaluate_code

DIMENSIONS = [
    int(d) for d in os.environ.get("DIMENSIONS", "5").split(",")
]  # LLaMEA's is 5; DIMENSIONS=10,20 designs one program for both

TASK_PROMPT = """
    The optimization algorithm should handle a wide range of tasks, which is evaluated on the BBOB test suite of 24 noiseless functions. Your task is to write the optimization algorithm in Python code. The code should contain an `__init__(self, budget, dim)` function and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.
    The func() can only be called as many times as the budget allows, not more. Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.
    Only these modules may be imported: numpy, math, random, statistics, itertools, operator, heapq, copy, collections, functools, typing, dataclasses, abc, bisect, enum, numbers, time.
    Give an excellent and novel heuristic algorithm to solve this task and also give it a one-line description with the main idea.
    """


def append(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


class RequestSeeds:
    """Request seeds: seed_base + n for the n-th request of the process that made the object.

    LLaMEA's default backend (loky) sends a pickled copy of the LLM to each worker. A plain itertools.count
    pickles at its current value, so every copy would return the same seed and identical prompts would give
    identical programs. In another process the seed is therefore drawn at random."""

    def __init__(self, seed_base):
        self.seed_base, self.n, self.pid = seed_base, 0, os.getpid()

    def __next__(self):
        if os.getpid() == self.pid:
            self.n += 1
            return self.seed_base + self.n - 1
        return self.seed_base + secrets.randbelow(2_000_000_000)


class LoggedLLM(OpenAI_LLM):
    """OpenAI-compatible client that records the time and token counts of every call. Every request
    carries its own sampling seed, seed_base + n for the n-th request. With one fixed seed on the server
    an identical prompt returns an identical answer, and LLaMEA (1+1) repeats the same prompt as long as
    nothing improves, so a run gets stuck on one program. The seed is logged with the call."""

    def __init__(self, *args, log_path, seed_base, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_path = log_path
        self.seeds = RequestSeeds(seed_base)
        self._client_kwargs["timeout"] = 3600  # a long answer on a slow server can take many minutes
        self.client = openai.OpenAI(**self._client_kwargs)

    def query(self, session_messages, max_retries: int = 3, default_delay: int = 10, max_tokens=None):
        for attempt in range(max_retries + 1):
            start = time.time()
            seed = next(self.seeds)
            try:
                # sent only if the caller sets it; LLaMEA's loop does not
                extra = {} if max_tokens is None else {"max_tokens": max_tokens}
                r = self.client.chat.completions.create(
                    model=self.model, messages=session_messages, seed=seed, **extra
                )
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                append(
                    self.log_path,
                    {"t": start, "seconds": time.time() - start, "seed": seed, "error": repr(e)},
                )
                # stop, because LLaMEA would count a call that got no answer as one of its programs
                if attempt == max_retries:
                    print(
                        "the model does not answer: stopped, --resume goes on from the last program",
                        flush=True,
                    )
                    os._exit(3)
                time.sleep(default_delay * (attempt + 1))
                continue
            u = r.usage
            append(
                self.log_path,
                {
                    "t": start,
                    "seconds": time.time() - start,
                    "seed": seed,
                    "prompt_tokens": getattr(u, "prompt_tokens", None),
                    "completion_tokens": getattr(u, "completion_tokens", None),
                    "finish_reason": r.choices[0].finish_reason,
                },
            )
            return r.choices[0].message.content or ""


class Evaluator:
    """A class, not a closure, so LLaMEA can pickle itself for a warm start."""

    def __init__(self, log_path, workers, timeout, budget=10_000):
        self.log_path, self.workers, self.timeout, self.budget = log_path, workers, timeout, budget

    def __call__(self, solution, explogger=None):
        start = time.time()
        try:
            got = [
                evaluate_code(
                    solution.code,
                    solution.name,
                    workers=self.workers,
                    timeout=self.timeout,
                    budget=self.budget,
                    dim=d,
                )
                for d in DIMENSIONS
            ]
            aucs, seconds = np.concatenate([a for a, _ in got]), sum(s for _, s in got)
        except BaseException as e:
            append(
                self.log_path,
                {"t": start, "seconds": time.time() - start, "name": solution.name, "error": repr(e)[:500]},
            )
            raise
        mean, std = float(np.mean(aucs)), float(np.std(aucs))
        append(
            self.log_path, {"t": start, "seconds": seconds, "name": solution.name, "aocc": mean, "std": std}
        )
        feedback = (
            f"The algorithm {solution.name} got an average Area over the convergence curve "
            f"(AOCC, 1.0 is the best) score of {mean:0.2f} with standard deviation {std:0.2f}."
        )
        solution.add_metadata("aucs", aucs.tolist())
        solution.set_scores(mean, feedback)
        return solution


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1", help="machine of the model server")
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument(
        "--budget", type=int, default=30, help="programs generated and evaluated (LLaMEA's budget)"
    )
    ap.add_argument("--parents", type=int, default=1)
    ap.add_argument("--offspring", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--model", default="qwen3-coder-next")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue the run of this folder with LLaMEA's own warm start, if it has one",
    )
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.chdir(a.out)
    np.random.seed(a.run)
    if a.resume and (saved := sorted(glob.glob("exp*/llamea_config.pkl"))):
        # LLaMEA saves itself after every program; the call in flight when the run stopped is asked again
        assert len(saved) == 1, saved
        es = LLaMEA.warm_start(os.path.dirname(saved[0]))
        assert es is not None and es.budget == a.budget and es.llm.model == a.model, (
            "the saved run is another one"
        )
        es.llm._client_kwargs["base_url"] = (
            f"http://{a.host}:{a.port}/v1"  # the server given now, not the one that was saved
        )
        es.llm.client = openai.OpenAI(**es.llm._client_kwargs)
        print("resumed at", len(es.run_history), "programs", flush=True)
        return finish(a, es.run())
    # Evaluations per run of an algorithm, as in the LLaMEA paper.
    eval_budget = 10000
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(
            {k: v for k, v in vars(a).items()}
            | {"eval_budget": eval_budget, "dimensions": DIMENSIONS, "t": time.time()},
            f,
            indent=1,
        )
    llm = LoggedLLM(
        "local",
        a.model,
        base_url=f"http://{a.host}:{a.port}/v1",
        log_path=os.path.join(a.out, "llm_calls.jsonl"),
        seed_base=1_000_000 * (a.run + 1),
    )
    evaluator = Evaluator(os.path.join(a.out, "evals.jsonl"), a.workers, a.timeout, eval_budget)
    common = dict(llm=llm, task_prompt=TASK_PROMPT, experiment_name=f"llamea-run{a.run}", budget=a.budget)
    if (a.parents, a.offspring) == (1, 1):  # the (1+1) form, used in the paper
        es = LLaMEA(
            evaluator,
            n_parents=1,
            n_offspring=1,
            elitism=True,
            HPO=False,
            eval_timeout=a.timeout * len(DIMENSIONS) + 60,
            max_workers=1,
            parallel_backend="threading",
            **common,
        )
    else:  # LLaMEA's own defaults for everything else (elitism, eval_timeout 3600, loky, max_workers up to 5)
        es = LLaMEA(evaluator, n_parents=a.parents, n_offspring=a.offspring, **common)
    with open(
        os.path.join(a.out, "config.json"), "w"
    ) as f:  # the settings LLaMEA ended up with, not only the arguments
        json.dump(
            {k: v for k, v in vars(a).items()}
            | {
                "eval_budget": eval_budget,
                "dimensions": DIMENSIONS,
                "t": time.time(),
                "llamea": {
                    k: getattr(es, k)
                    for k in (
                        "n_parents",
                        "n_offspring",
                        "elitism",
                        "parallel_backend",
                        "eval_timeout",
                        "max_workers",
                        "budget",
                    )
                },
            },
            f,
            indent=1,
        )
    finish(a, es.run())


def finish(a, best):
    append(
        os.path.join(a.out, "done.jsonl"),
        {
            "t": time.time(),
            "best_name": getattr(best, "name", None),
            "best_aocc": getattr(best, "fitness", None),
        },
    )


if __name__ == "__main__":
    main()
