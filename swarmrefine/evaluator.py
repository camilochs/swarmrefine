"""The test of a program: its 24 scores on one instance of the BBOB functions, or the text of its error.

    measure(code, i, seconds)     the scores on instance i, in a child process that is killed after that many seconds
    assemble(code, "Algorithm")   the program as one file that runs by itself, with numpy and nothing else

A program is checked before it runs (check_method): it may import only MODULES, and it reaches the function only by calling it.
The two run the same thing: the points are clipped to the bounds, and a program that returns or raises starts again with the
evaluations that are left, unless its last start evaluated nothing."""

import ast
import multiprocessing as mp
import os
import random
import re
import signal
import traceback
import warnings

import numpy as np


# ==================== the program as one file: what is run, and what a run of the system gives at the end
RUNTIME = '''
import random

import numpy as np


class _Stop(BaseException):  # not an Exception: a method's own `except Exception` must not swallow it
    pass


class _Bounds:
    def __init__(self, dim):
        self.lb, self.ub = np.full(dim, -5.0), np.full(dim, 5.0)


def _rstate(seed=None):
    return np.random.RandomState(np.random.randint(1 << 30) if seed is None else seed)


def _pyrandom(seed=None):
    return random.Random(np.random.randint(1 << 30) if seed is None else seed)


def _rng(seed=None):  # in the place of default_rng: an unseeded generator draws its seed from the run's seed
    return np.random.default_rng(np.random.randint(1 << 30) if seed is None else seed)


def _make_func(evaluate, dim):
    class Func:  # all a method gets of the problem: call it, and its bounds
        def __init__(self):
            self.bounds = _Bounds(dim)

        def __call__(self, x):  # clipped: outside the bounds f16 and f23 return a value and score another (penalty)
            return evaluate(np.clip(np.asarray(x, dtype=float).reshape(dim), -5.0, 5.0))
    return Func()


class Assembled:
    def __init__(self, budget=10000, dim=5):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        """The lowest value found, whose point is left in self.x. The program runs until the budget is spent: it is started again
        when it returns or raises, unless that start evaluated nothing."""
        left, used, best = self.budget, 0, float("inf")

        def evaluate(x):
            nonlocal left, used, best
            if left <= 0:
                raise _Stop()
            left -= 1
            y = float(func(x))
            used += 1
            if y < best:
                best, self.x = y, x.copy()
            return y
        try:
            while left > 0:
                start = used
                try:
                    _method()(budget=self.budget, dim=self.dim)(_make_func(evaluate, self.dim))  # the class is defined anew every time
                except (Exception, SystemExit):
                    pass
                if used == start:
                    break
        except _Stop:
            pass
        return best
'''


def normalise(code):
    """Three mechanical rewrites, the same for every program: a bare `except:` would swallow the signal that stops a method, an
    unseeded generator would make its runs impossible to repeat, and so would a new array that holds what the memory had."""
    code = re.sub(r"\bexcept\s*:", "except Exception:", code)
    for name, ours in (("default_rng", "_rng"), ("RandomState", "_rstate")):
        code = re.sub(rf"(?:\b(?:np|numpy)\.random\.)?\b{name}\s*\(", ours + "(", code)
    code = re.sub(r"\b(np|numpy)\.empty(_like)?(?=\()(?!\([^\n]*\bobject\b)", r"\1.zeros\2", code)
    return re.sub(r"\brandom\.Random\s*\(", "_pyrandom(", code)


def wrap(code, name):
    return (
        "def _method():\n"
        + "\n".join("    " + l for l in normalise(code).split("\n"))
        + f"\n    return {name}\n"
    )


def assemble(code, name):
    """One file that runs by itself: the frame above and the program inside a function."""
    return "\n".join([RUNTIME, wrap(code, name)])


# What a program may not contain. Python's introspection would lead from func to the problem behind it, with its optimum.
CLOSED_NAMES = {
    "getattr",
    "setattr",
    "delattr",
    "vars",
    "dir",
    "globals",
    "locals",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "threading",
    "memoryview",
    "__import__",
    "__builtins__",
}


CLOSED_ATTRS = {
    "tb_frame",
    "tb_next",
    "f_back",
    "f_locals",
    "f_globals",
    "f_builtins",
    "gi_frame",
    "cr_frame",
    "func_globals",
    "meta_data",
    "optimum",
}


OPEN_DUNDER = {"__init__", "__call__", "__name__", "__len__"}


MODULES = (
    "numpy",
    "math",
    "random",
    "statistics",
    "itertools",
    "operator",
    "heapq",
    "copy",
    "collections",
    "functools",
    "typing",
    "dataclasses",
    "abc",
    "bisect",
    "enum",
    "numbers",
    "time",
)


def check_method(code):
    """(class name, []) or (None, [what is wrong]). The class is the last one that defines __call__."""
    code = normalise(code)
    try:
        tree = ast.parse(code)
        compile(code, "<method>", "exec")
    except SyntaxError as e:
        return None, [f"SyntaxError: {e.msg} on line {e.lineno}: {(e.text or '').strip()[:120]}"]
    bad, name = set(), None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
            isinstance(d, ast.FunctionDef) and d.name == "__call__" for d in node.body
        ):
            name = node.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (
            node.attr in CLOSED_ATTRS or (node.attr.startswith("__") and node.attr not in OPEN_DUNDER)
        ):
            bad.add(f"the attribute .{node.attr} is not available")
        elif isinstance(node, ast.Name) and node.id in CLOSED_NAMES:
            bad.add(f"the name {node.id} is not available")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "__" in node.value.replace("__main__", "")
        ):
            bad.add("strings with a double underscore are not available")
        elif isinstance(node, ast.Global):
            bad.add("a global statement is not available")
        elif isinstance(node, ast.Attribute) and node.attr in ("SystemRandom",):
            bad.add(f"{node.attr} is not available (use np.random)")
        elif isinstance(node, ast.ExceptHandler) and (
            node.type is None or "BaseException" in ast.dump(node.type)
        ):
            bad.add("write `except Exception:` in place of a bare `except:`")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for mod in [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]:
                if mod.split(".")[0] not in MODULES:
                    bad.add(f"the module {mod} is not available (only: {', '.join(MODULES)})")
    if name is None:
        bad.add("the answer has no class with a method __call__(self, func)")
    if not bad:
        try:
            compile(
                wrap(code, name), "<method>", "exec"
            )  # it must also compile inside the assembled algorithm
        except SyntaxError as e:
            bad.add(f"SyntaxError: {e.msg}")
    return (None if bad else name), sorted(bad)


# ==================== one run
_ALG, _FIRST = {}, 0  # the program that this process runs, and the line of its first line in the file
EVALUATIONS = 10_000
RUN_SECONDS = 20  # limit of one run
TEST_SECONDS = 120  # limit of a test, which is 24 runs


class _Slow(BaseException):
    pass


def _alarm(*_):
    raise _Slow()


class _Over(BaseException):  # the budget is spent; a program's own `except Exception` must not swallow it
    pass


def one(task):
    """(AOCC, first error of the program or None) of one run; None if it is too slow, a text if it never evaluated. The program gets the same
    restricted object and is started again as in the assembled algorithm."""
    from ioh import get_problem, logger as ioh_logger

    from .aocc import aoc_logger, correct_aoc

    fid, iid, seed, dim, budget = task
    problem = get_problem(fid, iid, dim)
    log = aoc_logger(budget=budget, upper=1e2, triggers=[ioh_logger.trigger.ALWAYS])
    problem.attach_logger(log)
    n, low, error = 0, float("inf"), None

    def evaluate(x):
        nonlocal n, low
        if n >= budget:
            raise _Over()
        y = float(problem(x))
        n += 1
        if y < low:
            low = y
        return y

    np.random.seed(seed)
    random.seed(seed)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(RUN_SECONDS)
    try:
        while True:  # started again when it returns, as in the assembled algorithm
            start = n
            try:
                _ALG["_method"]()(budget=budget, dim=dim)(_ALG["_make_func"](evaluate, dim))
            except (Exception, SystemExit) as e:
                if error is None:
                    line = [
                        f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "<string>"
                    ]
                    error = f"{type(e).__name__}: {e}"[:300] + (
                        f" (line {line[-1] - _FIRST})" if line else ""
                    )
            if n == start:
                break
    except _Over:
        pass
    except _Slow:
        return None
    finally:
        signal.alarm(0)
    if low == float("inf"):
        return error or "the program ended without evaluating the function"
    return float(correct_aoc(problem, log, budget)), error


# ==================== zeros in new arrays: what np.empty finds in the memory changes from one run to the next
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
    """exec(text, space) with zeros in the new arrays; the lines keep their numbers."""
    tree = ast.parse(text)
    space["_where"] = _where
    exec(compile(ast.fix_missing_locations(_Zeros(tree).visit(tree)), "<string>", "exec"), space)


def _load(text):
    """The program inside the text of the assembled algorithm, so its names mean the same alone and assembled."""
    global _FIRST, _ALG
    _FIRST = text[: text.index("\ndef _method():")].count("\n") + 2
    warnings.simplefilter("ignore")
    _ALG = {}
    execute(text, _ALG)


# ==================== a program in a process of its own
def _child(conn, text, tasks):
    try:
        _load(text)
        out = []
        for t in tasks:
            r = one(t)
            if not isinstance(r, tuple):
                conn.send(r or "a run was too slow")
                return
            out.append(r)
        conn.send(out)
    except BaseException as e:
        conn.send(f"{type(e).__name__}: {e}"[:300])


def run_tasks(code, name, tasks, limit=600):
    """What `one` returns for each task, on this core, or an error text. In a child process, so a crash ends only the program."""
    here, there = mp.get_context("fork").Pipe(duplex=False)
    p = mp.get_context("fork").Process(target=_child, args=(there, assemble(code, name), tasks))
    p.start()
    there.close()
    try:
        out = here.recv() if here.poll(limit) else "the program is too slow"
    except EOFError:
        out = "the program ended its process"
    if p.is_alive():
        p.kill()
    p.join()
    return out


def parameters(tree):
    """The parameters of a program, which are the numbers in its code, except indices, 0, 1 and tolerances under 1e-5."""
    skip = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript):
            skip |= {id(m) for m in ast.walk(n.slice)}
        if isinstance(n, ast.keyword) and n.arg in ("axis", "ord", "ddof"):
            skip |= {id(m) for m in ast.walk(n.value)}
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and id(n) not in skip
        and (
            (type(n.value) is int and n.value >= 2) or (type(n.value) is float and 1e-5 <= abs(n.value) < 1e9)
        )
    ]


def write(path, data):
    """A file that is there whole or is not there."""
    with open(path + ".tmp", "wb") as h:
        h.write(data)
    os.replace(path + ".tmp", path)


def block(iids):
    """The runs of a test: function, instance, seed, dimension and evaluations."""
    dim = int(os.environ.get("SWARMREFINE_DIM", 5))
    return [(f, i, 10_000 + i, dim, EVALUATIONS) for f in range(1, 25) for i in iids]


def per_instance(code, iids, limit):
    """{instance: 24 scores}, or an error text. A program that raises in more than half of its runs counts as failed."""
    name, bad = check_method(code)
    if re.search(
        r"ctypeslib|\b_os\b|\.sys\b|\.inspect\b|import\s+(sys|inspect)", code
    ):  # ways to other modules through the allowed ones
        name, bad = None, ["ctypeslib, sys, inspect and _os are not available"]
    if not name:
        return "; ".join(bad)
    iids = list(iids)
    out = run_tasks(code, name, block(iids), limit)
    if isinstance(out, str):
        return out
    wrong = [c[1] for c in out if c[1]]
    if len(wrong) > len(out) / 2:
        return wrong[0]
    a = np.array([c[0] for c in out]).reshape(24, len(iids))
    return {i: a[:, j] for j, i in enumerate(iids)} if np.isfinite(a).all() else "a score is not a number"


def measure(code, i, limit):
    """24 scores on instance i, or an error text."""
    out = per_instance(code, [i], limit)
    return out if isinstance(out, str) else out[i]
