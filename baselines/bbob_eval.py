"""Evaluation of a generated algorithm on BBOB, in the protocol of LLaMEA (arXiv 2405.20132, Sections V-B and V-C).

Authors' code: LLaMEA 1.7.1, commit ad55d36, MIT license, https://github.com/XAI-liacs/LLaMEA
  Imported from it: the AOCC logger and correction of misc/utils.py (log10 precision clipped to [1e-8, 1e2])
  and the list of standard-library modules LLaMEA allows (llamea.utils._add_builtins_into).
Ours: everything in this file.

An algorithm is a Python class with __init__(self, budget, dim) and __call__(self, func). It runs on the 24
noiseless BBOB functions, on the given instances and seeds, with `budget` evaluations per run. The score of
one run is the AOCC; the score of the algorithm is the mean over all runs.

The runs of one algorithm are spread over `workers` processes. The code is first loaded in a separate process
with a time limit (LOAD_TIMEOUT), so a syntax error or a missing class fails at once, and code that runs at
module level (a loop, a call to exit, a global seed) cannot stall or change the calling process.

Each run seeds numpy and the standard-library `random` with the run's seed. Generated programs often use
`random`, and without this the same instance and seed would not be the same run.

Generated code may import only numpy and the standard-library modules that LLaMEA allows. The environment
can hold ready-made optimizers (cma, scipy, pymoo), and a call to one of them is not a designed algorithm.
LLaMEA's own prepare_namespace does not stop an installed library, because exec runs the import statement
anyway, so the code is checked before it runs.

np.empty, np.empty_like, np.ndarray and ufuncs with where= and no out= are rewritten to give zeros.

Optional: if the environment variable EVAL_SLOTS_DIR is set, an evaluation first takes one of EVAL_SLOTS lock
files in that folder (default 2), so that several runs on one machine take turns and a wall-clock limit does
not fail programs because of load. The paper's runs did not set it.

Run: this is a module; run_llamea.py and run_llamea_hpo.py import it (evaluate_code is the entry point).
It writes no results; its callers record them. It needs a checkout of LLaMEA on PYTHONPATH for `misc`."""

import ast
import contextlib
import fcntl
import multiprocessing as mp
import os
import random
import re
import time
import traceback

import numpy as np
from ioh import get_problem
from ioh import logger as ioh_logger
from llamea.utils import _add_builtins_into
from misc import OverBudgetException, aoc_logger, correct_aoc

_ALG = None
LOAD_TIMEOUT = 60  # seconds to define the class; a choice, far above what a program needs

# The five groups of the noiseless BBOB suite, by function id.
GROUPS = [
    ("separable", range(1, 6)),
    ("low or moderate conditioning", range(6, 10)),
    ("high conditioning and unimodal", range(10, 15)),
    ("multimodal with adequate global structure", range(15, 20)),
    ("multimodal with weak global structure", range(20, 25)),
]


def check_imports(code: str, allowed=("numpy",)):
    """Raise ImportError naming every module the code imports outside the allowed list."""
    ok = list(allowed)
    _add_builtins_into(ok)
    bad = []
    for node in ast.walk(ast.parse(code, "<string>")):  # same file name as exec, for the error line
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = ["." if node.level else node.module]
        elif isinstance(node, ast.Name) and node.id in ("__import__", "importlib", "exec", "eval"):
            modules = [node.id]
        else:
            continue
        bad += [m for m in modules if m.split(".")[0] not in ok]
    if bad:
        raise ImportError(
            f"Not allowed: {', '.join(sorted(set(bad)))}. "
            f"Only these modules may be imported: {', '.join(ok)}."
        )


# Every new array of a program holds zeros, for every system scored: what np.empty leaves in memory is not part of
# the program, and a score must not depend on it.
class _Zeros(ast.NodeTransformer):
    def __init__(self, tree):
        self.np = {"np", "numpy"} | {
            a.asname
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
            if a.name == "numpy" and a.asname
        }

    def visit_Attribute(self, n):
        self.generic_visit(n)
        if n.attr in ("empty", "empty_like") and isinstance(n.value, ast.Name) and n.value.id in self.np:
            n.attr = "zeros" + n.attr[5:]
        return n

    def visit_Call(self, n):
        if any(
            isinstance(x, ast.Name) and x.id == "object" for x in n.args[1:] + [k.value for k in n.keywords]
        ):
            return n  # an array of objects holds None already
        self.generic_visit(n)
        f, named = n.func, {k.arg for k in n.keywords}
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "ndarray"
            and isinstance(f.value, ast.Name)
            and f.value.id in self.np
            and "buffer" not in named
        ):
            f.attr = "zeros"
        elif "where" in named and "out" not in named:
            n.args.insert(0, f)
            n.func = ast.copy_location(ast.Name("_where", ast.Load()), n)
        return n

    def visit_ImportFrom(self, n):
        for a in n.names:
            if n.module == "numpy" and a.name in ("empty", "empty_like"):
                a.name, a.asname = "zeros" + a.name[5:], a.asname or a.name
        return n


def _where(f, *a, **k):  # a ufunc with where= and no out= leaves the other places as the memory was
    if not isinstance(f, np.ufunc):
        return f(*a, **k)
    r = f(*a, out=None, **k)  # only for the shape and the type
    out = tuple(np.zeros_like(x) for x in (r if f.nout > 1 else (r,)))
    f(*a, out=out, **k)
    got = tuple(x if x.ndim else x[()] for x in out)
    return got if f.nout > 1 else got[0]


def execute(text, space):
    """exec(text, space) with zeros in the new arrays, unless EMPTY_ARRAYS is "keep"; the lines keep their numbers."""
    if os.environ.get("EMPTY_ARRAYS") == "keep":
        exec(compile(text, "<string>", "exec"), space)
        return
    tree = ast.parse(text)
    space["_where"] = _where
    exec(compile(ast.fix_missing_locations(_Zeros(tree).visit(tree)), "<string>", "exec"), space)


def _load(code: str, name: str, allowed=("numpy",)):
    global _ALG
    check_imports(code, allowed)
    namespace: dict = {}
    execute(code, namespace)
    _ALG = namespace[name]


def _one(task, traced=False):
    fid, iid, seed, dim, budget = task
    problem = get_problem(fid, iid, dim)
    log = aoc_logger(budget=budget, upper=1e2, triggers=[ioh_logger.trigger.ALWAYS])
    problem.attach_logger(log)
    np.random.seed(seed)
    random.seed(seed)
    algorithm = None
    try:
        algorithm = _ALG(budget=budget, dim=dim)
        algorithm(problem)
    except OverBudgetException:
        pass
    except Exception as e:
        # The traceback does not travel back to the calling process: keep the failing line of the
        # candidate code (exec'd code has the file name "<string>") on the exception itself.
        # 0 when the call itself failed before any line of the candidate ran (a class that does
        # not take budget and dim, for instance); the caller then points at the class statement.
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "<string>"]
        e.candidate_line = lines[-1] if lines else 0
        raise
    auc = float(correct_aoc(problem, log, budget))
    # traced: also what the algorithm recorded about its own run (an attribute `trace`, None if it keeps none)
    return (auc, getattr(algorithm, "trace", None)) if traced else auc


def _one_traced(task):
    return _one(task, traced=True)


def _class_line(code, name):
    """Line of the statement that defines the class the evaluator runs (1 if it is not found)."""
    for number, text in enumerate(code.split("\n"), 1):
        if re.match(rf"[ \t]*class\s+{re.escape(name)}\b", text):
            return number
    return 1


def _raise_at(error, line):
    """Re-raise `error` from a frame named "<string>" at `line`.

    LLaMEA's Solution.set_scores reads the failing line of the program from such a frame. Without it, an error
    raised in a worker process is reported to the model at a line of multiprocessing/pool.py."""
    exec(compile("\n" * (line - 1) + "raise error", "<string>", "exec"), {"error": error})


def _probe(conn, code, name, allowed):
    """Load the candidate in a child process and send back None, or the error and its line."""
    try:
        _load(code, name, allowed)
        conn.send(None)
    except BaseException as e:
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "<string>"]
        line = lines[-1] if lines else 0
        if not isinstance(e, Exception):  # exit() at module level must not end the caller
            e = RuntimeError(f"{type(e).__name__} raised while defining the class")
        try:
            conn.send((e, line))
        except Exception:  # an exception that does not pickle
            conn.send((RuntimeError(f"{type(e).__name__}: {e}"), line))


def _load_isolated(code, name, allowed, ctx):
    check_imports(code, allowed)  # parses only; a syntax error is raised here, in the caller
    here, there = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_probe, args=(there, code, name, allowed))
    proc.start()
    there.close()
    try:
        if not here.poll(LOAD_TIMEOUT):
            raise TimeoutError(f"defining the class took longer than {LOAD_TIMEOUT} seconds")
        try:
            result = here.recv()
        except EOFError:  # the child died without answering (a crash of the interpreter, for instance)
            result = (RuntimeError("the process that defines the class ended without an answer"), 0)
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join()
    if result is not None:
        error, line = result
        _raise_at(error, line or _class_line(code, name))


@contextlib.contextmanager
def _eval_turn():
    """Hold one of the node's shared evaluation turns (see the module docstring)."""
    folder = os.environ.get("EVAL_SLOTS_DIR")
    if not folder:
        yield
        return
    n = int(os.environ.get("EVAL_SLOTS", "2"))
    os.makedirs(folder, exist_ok=True)
    while True:
        for k in range(n):
            f = open(os.path.join(folder, f"slot{k}.lock"), "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(1)


def evaluate_code(
    code,
    name,
    fids=range(1, 25),
    iids=(1, 2, 3),
    seeds=(0, 1, 2),
    dim=5,
    budget=10_000,
    workers=4,
    timeout=1200,
    allowed=("numpy",),
):
    """Return (array of per-run AOCC, wall seconds). Raises on any error or on timeout."""
    results, seconds = _evaluate(code, name, fids, iids, seeds, dim, budget, workers, timeout, allowed, _one)
    return np.array(results), seconds


def evaluate_code_traced(
    code,
    name,
    fids=range(1, 25),
    iids=(1, 2, 3),
    seeds=(0, 1, 2),
    dim=5,
    budget=10_000,
    workers=4,
    timeout=1200,
    allowed=("numpy",),
):
    """evaluate_code, plus what each run of the algorithm recorded about itself in its attribute `trace`
    (None if it keeps none): (array of AOCC, seconds, list of traces in the order of the runs).
    The scores are evaluate_code's."""
    results, seconds = _evaluate(
        code, name, fids, iids, seeds, dim, budget, workers, timeout, allowed, _one_traced
    )
    return np.array([r[0] for r in results]), seconds, [r[1] for r in results]


def _evaluate(code, name, fids, iids, seeds, dim, budget, workers, timeout, allowed, work):
    ctx = mp.get_context("forkserver")
    _load_isolated(code, name, allowed, ctx)  # fail fast, outside the calling process
    tasks = [(f, i, s, dim, budget) for f in fids for i in iids for s in seeds]
    with _eval_turn():
        for attempt in range(3):
            try:
                return _run_pool(code, name, allowed, tasks, workers, timeout, ctx, time.time(), work)
            except PoolStartError:
                if attempt == 2:
                    raise EvaluatorDown("the evaluation workers did not start in three attempts") from None


class EvaluatorDown(RuntimeError):
    """The evaluator could not score the program for a reason that is not the program's."""


class PoolStartError(RuntimeError):
    """The workers of a pool never came up.

    Workers can die while starting (FileNotFoundError when the pool's semaphore is rebuilt). The pool then
    respawns them until the time limit and a good program is recorded as too slow; a new pool works."""


POOL_START_SECONDS = 120  # the program loads in under 60 s (_load_isolated checked it); a choice with margin


def _alive():
    return True


def _run_pool(code, name, allowed, tasks, workers, timeout, ctx, start, work=None):
    with ctx.Pool(workers, initializer=_load, initargs=(code, name, allowed)) as pool:
        try:
            pool.apply_async(_alive).get(timeout=POOL_START_SECONDS)
        except mp.TimeoutError:
            raise PoolStartError() from None
        try:
            results = pool.map_async(work or _one, tasks, chunksize=1).get(timeout=timeout)
        except mp.TimeoutError:
            raise TimeoutError(f"the evaluation took longer than {timeout} seconds") from None
        except Exception as e:
            line = getattr(e, "candidate_line", None)
            if line is None:
                raise
            _raise_at(e, line or _class_line(code, name))
    return results, time.time() - start


def group_means(aucs, fids=range(1, 25)):
    """Mean AOCC of each BBOB group, from the array evaluate_code returns (runs ordered by function)."""
    per_function = dict(zip(fids, np.asarray(aucs).reshape(len(fids), -1).mean(axis=1)))
    return [float(np.mean([per_function[f] for f in group])) for _, group in GROUPS]
