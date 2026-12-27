"""SwarmRefine: a language model proposes optimization algorithms and a swarm of agents, one on each core, refines them.

    python -m swarmrefine.swarm --folder runs/one --agents 8 --minutes 39 --calls 100 --url http://127.0.0.1:8000 --model NAME

The pieces, with the names of the paper:

Write    A free agent asks the model for a new algorithm when it is the moment for a call. The request is always the same.
Repair   An algorithm that does not run is changed without the model: a statement is taken out, or a missing value is given.
Choose   An agent draws an algorithm, and one of its configurations, by their estimated scores and the errors of these.
Change   It multiplies or divides one parameter by 2^r, with r uniform in (0, 1). A test on one instance compares the new
         configuration with the one it comes from, and it stays if its score is higher.
Join     The agents work apart until every answer has been tested. Then a sequential halving selects one algorithm, and all the
         agents refine it in a common record, with crossover and difference moves.
Compare  A second sequential halving, on instances that no agent used, selects the final algorithm.

What a run leaves in its folder:

final_algorithm.py   the result: one file with a class, Assembled(budget, dim), that is called with the function to minimize
final.json           the configurations of the final comparison, their tests, and which one won
best_algorithm.py    the one with the highest estimate so far; when the run ends, what it would return without Compare
progress.jsonl       a line about that one every few seconds
config-0.json        the arguments of the run
ledger/              the record: one line for each test, change, decision and call
board/               the components, algorithms and configurations, a file for each
common/              the ledger and the board of the agents once they have joined
mark.json            the minute at which the last answer had been tested
selected.json        the algorithm that the agents refine together
agent-NNNN.jsonl     what each agent did, with the prompt and the answer of every call

An algorithm is a set of components, Python functions that share a memory. A configuration, theta in this code, is
{component: (id of its code, values of its parameters, or None for the values that the model wrote)}."""

import argparse
import ast
import concurrent.futures as cf
import glob
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import re
import signal
import sys
import time
import traceback
import urllib.request

import numpy as np

from .evaluator import MODULES, TEST_SECONDS, assemble, measure, normalise, parameters, write

PIECES = ("join", "choose", "change", "pooling", "repair")
# Instances begin at these numbers: the first test of an algorithm, the two sequential halvings, the tests that accept a
# configuration. What selects the result was not used to refine it: a selection that needs more than 400 instances takes
# the others from FAR on.
FIRST_TEST, COMPARISONS, CHANGES, FAR = 200, 600, 1000, 300_000
LAST_CALL = 6 / 7  # with another --recording-share, what is asked for after this part of the time is left out
FIXED = dict(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


# ==================== the request to the model
# To design algorithms for another task, change this text and the other places that AGENTS.md lists.
TASK = f"""You are a highly skilled computer scientist in the field of natural computing. Your task is to design novel metaheuristic algorithms to solve black box optimization problems.
The algorithm is evaluated on the BBOB test suite of 24 noiseless functions, functions f1 to f24, in dimension {{dim}}, with a budget of 10000 function evaluations per run. Each function has a search space between -5.0 (lower bound) and 5.0 (upper bound) in every coordinate. The score of a run is the area over its convergence curve (AOCC): it is higher the sooner the best value found gets close to the optimum, up to a precision of 1e-8. 1.0 is the best.

The algorithm is made of PARTS: top-level Python functions that take one argument, s, the memory they share. The parts exchange information only through attributes of s, so any part can be replaced by another version of it. One of them is `run(s)`, the main loop, which calls the others by name. When `run` begins, s already has: s.f(x), which evaluates a numpy array of length s.dim (clipped to the bounds) and returns a float; s.dim; s.lb and s.ub, arrays with the bounds; s.budget, the evaluations this run has; s.used, the evaluations spent so far; s.best and s.x_best, the best value found and its point. These are kept up to date by s.f. When the budget is spent the run ends by itself; if `run` returns before, it is started again with a new s and the evaluations left.
numpy is available as np, and math and random too. Only these modules may be imported: {", ".join(MODULES)}. Not available: getattr, setattr, eval, exec, open, globals. The code must be complete and must run without errors."""

ANSWER_FORM = """Split it in 4 to 8 parts, `run` included, so that each part holds one decision of the algorithm (each one could be replaced without touching the others). Write, before each part, a comment with the attributes of s it reads and writes. One of the parts is `adapt(s)`: it adjusts the numbers that control the search by itself during the run, from what the run has observed, and `run` calls it regularly. Starting values and rates are written in the parts that use them. Answer in this format:
# Description: <one line with the main idea>
```python
<the parts>
```"""

REQUEST = "Design a complete algorithm that is strong on many kinds of functions. " + ANSWER_FORM


# ==================== the program around the components
# Memory counts the evaluations itself, and an algorithm that returns starts again with the evaluations it has left. When a
# start spends none, the evaluator starts the whole program again: s.budget reads as at the beginning, but only what is left
# can be spent. It ends when the budget is spent, or when the program spends none from its first start.
FRAME = '''import math
import random
import numpy as np


class Memory:
    """The count of evaluations belongs to the frame: a part that writes `used` or `budget` changes nothing. Reason: the model writes
    `s.used += 1` after `s.f(x)`, which counts already, so programs ended their search at half of the budget."""
    def __init__(self, budget):
        self.spent, self.given = [0], budget

    used = property(lambda s: s.spent[0], lambda s, v: None)
    budget = property(lambda s: s.given, lambda s, v: None)


def build():
{parts}
    return run


class Algorithm:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        left, error = self.budget, None
        while left > 0:
            s = Memory(left)
            s.dim, s.best, s.x_best = self.dim, float("inf"), None
            s.lb, s.ub = np.full(self.dim, -5.0), np.full(self.dim, 5.0)

            def f(x, s=s):
                x = np.clip(np.asarray(x, dtype=float).reshape(s.dim), -5.0, 5.0)
                y = func(x)
                s.spent[0] += 1
                if y < s.best:
                    s.best, s.x_best = y, x.copy()
                return y
            s.f = f
            try:
                build()(s)
            except Exception as e:
                error = error or e
            left -= s.used
            if s.used == 0:
                break
        if error:
            raise error
'''


# ==================== from an answer to components, and from a configuration to a program
class _PlainAttributes(ast.NodeTransformer):
    """The model may not use getattr or delattr, but with a fixed name they only read or delete an attribute of the memory. They
    are written as such, so that the algorithm is not refused."""

    def visit_Expr(self, n):
        self.generic_visit(n)
        c = n.value
        if (
            isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id == "delattr"
            and len(c.args) == 2
            and isinstance(c.args[0], ast.Name)
            and isinstance(c.args[1], ast.Constant)
            and str(c.args[1].value).isidentifier()
            and "__" not in c.args[1].value
        ):
            return ast.Delete([ast.Attribute(c.args[0], c.args[1].value, ast.Del())])
        return n

    def visit_Call(self, n):
        self.generic_visit(n)
        if (
            isinstance(n.func, ast.Name)
            and n.func.id == "getattr"
            and len(n.args) in (2, 3)
            and isinstance(n.args[0], ast.Name)
            and isinstance(n.args[1], ast.Constant)
            and str(n.args[1].value).isidentifier()
            and "__" not in n.args[1].value
        ):
            read = ast.Attribute(n.args[0], n.args[1].value, ast.Load())
            if len(n.args) == 2:
                return read
            return ast.IfExp(ast.Call(ast.Name("hasattr", ast.Load()), n.args[:2], []), read, n.args[2])
        return n


def code_of(answers):
    """The code of an answer: its longest block, or all the blocks together when the components came in separate ones."""
    code = max((c for _, c in answers), key=len)
    try:
        return code if {"run", "adapt"} <= set(components_of(code)) else "\n\n".join(c for _, c in answers)
    except (SyntaxError, ValueError):
        return "\n\n".join(c for _, c in answers)


def components_of(code):
    """{name: code} of the components. What is not a component (imports, constants, helpers) goes under "" and all of them see it."""
    out, common = {}, []
    tree = _PlainAttributes().visit(ast.parse(normalise(code)))
    for n in tree.body:
        if (
            isinstance(n, ast.FunctionDef)
            and len(n.args.args) == 1
            and n.args.args[0].arg == "s"
            and not n.args.defaults
        ):
            out[n.name] = ast.unparse(n)
        elif not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)) and not isinstance(
            n, ast.If
        ):
            common.append(ast.unparse(n))
    return {"": "\n".join(common), **out}


def with_values(code, values):
    """The code with these values in its parameters; None leaves them as the model wrote them."""
    if values is None:
        return code
    tree = ast.parse(code)
    for n, v in zip(parameters(tree), values, strict=True):
        n.value = v
    return ast.unparse(tree)


def values_of(code):
    return tuple(n.value for n in parameters(ast.parse(code)))


def indent(text, k):
    return "\n".join(" " * k + l if l.strip() else "" for l in text.split("\n"))


def program(theta, components):
    """The complete program of a configuration."""
    texts = {p: with_values(components[c]["code"], x) for p, (c, x) in theta.items()}
    parts = [indent(texts[""], 4)] if texts.get("") else []
    for p, t in texts.items():
        if p:  # a component sees the others by name, and its own helpers stay its own
            parts.append(f"    def _make_{p}():\n{indent(t, 8)}\n        return {p}\n    {p} = _make_{p}()")
    return FRAME.replace("{parts}", "\n".join(parts))


def identity(algorithm, theta):
    """The same configuration has the same id, whoever finds it."""
    parts = sorted((p, c, x) for p, (c, x) in theta.items())
    return hashlib.sha256(json.dumps([algorithm, parts]).encode()).hexdigest()[:16]


# ==================== Repair
MISSING_VALUES = ("0", "1", "None", "[]", "{}", "s.dim", "s.budget", "s.best", "s.x_best", "s.lb", "s.ub")


def locate(program, error):
    """(component, line of its code) that an error names in the assembled program, or None. An error inside `s.f`, as with a point
    of another size, names a line of the frame: no statement of the algorithm is found, and it is discarded."""
    n = re.findall(r"\(line (\d+)\)", error)
    if not n:
        return None
    lines, n = program.split("\n"), int(n[-1])
    for k in range(min(n, len(lines)) - 1, -1, -1):
        m = re.match(r"    def _make_(\w+)\(\):$", lines[k])
        if m or lines[k] == "def build():":
            return (m[1] if m else ""), n - k - 1
    return None


def without_statement(code, line=None, name=None):
    """Variants of a component: without the innermost statement of a line (the branches of an `if` are also always or never taken),
    or without the innermost statements that use a name."""
    out = []
    tree = ast.parse(code)
    S = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.stmt) and not isinstance(n, (ast.FunctionDef, ast.ClassDef))
    ]
    uses = lambda n: any(isinstance(x, ast.Name) and x.id == name for x in ast.walk(n))
    if name:
        hit = [
            n
            for n in S
            if uses(n) and not any(m is not n and isinstance(m, ast.stmt) and uses(m) for m in ast.walk(n))
        ]
    else:
        hit = [n for n in S if n.lineno <= line <= n.end_lineno]
        hit = [max(hit, key=lambda n: (n.lineno, -n.end_lineno))] if hit else []
    if not hit:
        return out

    def variant(change):
        places = [k for k, n in enumerate(ast.walk(tree)) if any(n is h for h in hit)]
        t = ast.parse(code)
        nodes = list(ast.walk(t))
        chosen = [nodes[k] for k in places]

        class T(ast.NodeTransformer):
            def visit(self, n):
                return change(n) if any(n is h for h in chosen) else self.generic_visit(n)

        return ast.unparse(ast.fix_missing_locations(T().visit(t)))

    if not name and isinstance(hit[0], (ast.If, ast.While)):
        for v in (False, True) if isinstance(hit[0], ast.If) else (False,):
            out.append(variant(lambda n, v=v: type(n)(ast.Constant(v), n.body, n.orelse)))
    out.append(variant(lambda n: ast.Return(None) if isinstance(n, ast.Return) else ast.Pass()))
    return out


def variants(codes, program, error):
    """The algorithms to try after an error, as {component: code}."""
    m = re.search(r"'Memory' object has no attribute '(\w+)'", error)
    if m and "run" in codes:  # an attribute that nobody set: `run` begins by giving it a value
        t = ast.parse(codes["run"])
        f = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        body = f.body
        k = 1 if ast.get_docstring(f) else 0
        for v in MISSING_VALUES:
            f.body = body[:k] + ast.parse(f"s.{m[1]} = {v}").body + body[k:]
            yield {**codes, "run": ast.unparse(t)}
        return
    m = re.search(r"the name (\w+) is not available", error)
    if m:
        new = {p: (without_statement(c, name=m[1]) or [c])[0] for p, c in codes.items() if c}
        if new != {p: c for p, c in codes.items() if c}:
            yield {**codes, **new}
        return
    w = locate(program, error)
    if w and codes.get(w[0]):
        for c in without_statement(codes[w[0]], line=w[1]):
            yield {**codes, w[0]: c}


def repair(codes, assemble, run, error, seconds):
    """({component: code}, score) of the best variant that runs, or None. A variant that fails with another error is repaired in turn.
    assemble(codes) gives the program; run(program, seconds) gives its score, or the text of its error."""
    end = time.time() + seconds
    seen = set()
    todo = [(codes, error)]
    while todo and time.time() < end:
        codes, error = todo.pop()
        good, more = [], []
        for c in variants(codes, assemble(codes), error):
            p = assemble(c)
            if p in seen or time.time() >= end:
                continue
            seen.add(p)
            r = run(p, end - time.time())
            if isinstance(r, str):
                more.append((c, r))
            else:
                good.append((r, len(good), c))
        if good:
            r, _, c = max(good, key=lambda x: (x[0], -x[1]))
            return c, r
        todo += [x for x in reversed(more) if x[1] != error]
    return None


# ==================== the record and the board
class Record:
    """What happened, one line of JSON for each fact, in files that only grow. A line has a type, t:

    first test   the 24 scores of an initial configuration
    test         the mean score of a configuration on an instance
    change       a configuration made from its parent
    decision     whether it was accepted, with its gain
    failure      a configuration that does not run
    call         an answer of the model that has been tested

    only: the agent whose own lines are read, while the agents work apart; first tests and calls are read by all."""

    def __init__(self, folder, node, only=None):
        self.only = only
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.file = os.path.join(folder, f"ledger-{node:04d}.jsonl")
        self.at = {}  # how much of each file has been read
        self.scores = {}  # {configuration: {instance: {agent: score}}}
        self.changes = set()
        self.decided = set()
        self.failed = set()
        self.first_tests = {}
        self.own = {}  # {configuration: {instance: score}}, without the test that decided its acceptance
        self.calls = []
        self.total = 0

    def add(self, **x):
        fd = os.open(self.file, os.O_CREAT | os.O_WRONLY | os.O_APPEND)
        try:
            os.write(
                fd, (json.dumps(x) + "\n").encode()
            )  # in one write, so lines of several agents do not mix
        finally:
            os.close(fd)

    def write(self, **x):
        """Writes a line and takes it at once, as it will be read."""
        self.add(**x)
        self.take(json.loads(json.dumps(x)))

    def read(self):
        for f in glob.glob(os.path.join(self.folder, "ledger-*.jsonl")):
            with open(f, "rb") as h:
                h.seek(self.at.get(f, 0))
                new = h.read()
            new = new[: new.rfind(b"\n") + 1]  # a line that is being written is left for the next time
            self.at[f] = self.at.get(f, 0) + len(new)
            for line in new.splitlines():
                self.take(json.loads(line))
        return self

    def take(self, x):
        t = x["t"]
        if (
            self.only is not None
            and t in ("test", "change", "failure", "decision")
            and x["agent"] != self.only
        ):
            return
        if t == "test":
            seen = self.scores.setdefault(x["id"], {}).setdefault(x["i"], {})
            if x["agent"] not in seen:
                self.total += 1
                if not seen and (x["id"] in self.decided or x["id"] not in self.changes):
                    self.own.setdefault(x["id"], {})[x["i"]] = x["mean"]
            seen[x["agent"]] = x["mean"]
        elif t == "first test":
            self.total += x["j"] not in self.first_tests.get(x["id"], {})
            self.first_tests.setdefault(x["id"], {})[x["j"]] = x["f"]
        elif t == "change":
            self.changes.add(x["id"])
            if x["id"] not in self.decided:
                # The test that decides whether a change is accepted says too much of it, since only good ones are
                # accepted. Only what is tested afterwards enters its estimate.
                self.own.pop(x["id"], None)
        elif t == "failure":
            self.failed.add(x["id"])
        elif t == "decision":
            self.decided.add(x["id"])
        elif t == "call":
            self.calls.append(x)

    def alone(self, i):
        """The scores of a configuration on the instances that did not decide its acceptance."""
        return [float(np.mean(f)) for f in self.first_tests.get(i, {}).values()] + list(
            self.own.get(i, {}).values()
        )


class Board:
    """The algorithms, their components and every accepted configuration, each one in a file that is written whole.
    only: of the accepted configurations, those of this agent. earliest: if several agents found the same one, the first."""

    def __init__(self, path, only=None, earliest=False):
        self.path = path
        self.only = only
        self.earliest = earliest
        self.seen = set()
        self.algorithms = {}
        self.components = {}
        self.configurations = {}
        os.makedirs(path, exist_ok=True)

    def publish(self, name, **item):
        item = dict(dict(id=name, time=time.time()), **item)
        write(os.path.join(self.path, name + ".item"), pickle.dumps(item))

    def read(self):
        for f in sorted(set(os.listdir(self.path)) - self.seen):
            if f.endswith(".item"):
                with open(os.path.join(self.path, f), "rb") as h:
                    x = pickle.load(h)
                self.seen.add(f)
                d = {
                    "configuration": self.configurations,
                    "component": self.components,
                    "algorithm": self.algorithms,
                }[x["kind"]]
                if (
                    self.only is not None
                    and x["kind"] == "configuration"
                    and x["parent"] is not None
                    and x["agent"] != self.only
                ):
                    continue
                if not self.earliest or x["id"] not in d or x["time"] < d[x["id"]]["time"]:
                    d[x["id"]] = x
        return self


def estimates(board, rec):
    """{configuration: (m, v)}, its estimated score and the variance of that estimate. An accepted configuration starts from the
    estimate of its parent plus its gain, and v grows by the variance of one test. The tests it gets later correct both."""
    out = {}
    alone = {i: rec.alone(i) for i in board.configurations}
    # the variance of one test, pooled over the configurations with more than one
    spread = [np.var(v) * len(v) for v in alone.values() if len(v) > 1]
    free = sum(len(v) - 1 for v in alone.values() if len(v) > 1)
    firsts = [x for v in alone.values() for x in v]
    noise = (
        sum(spread) / free if free and sum(spread) > 0 else (float(np.var(firsts)) if firsts else 0.0) or 1.0
    )

    def of(i):
        if i not in out:
            x = board.configurations[i]
            p = alone[i]
            if x["parent"] in board.configurations:
                m, v = of(x["parent"])
                m, v = m + x["gain"], v + noise
                if p:
                    w = v / (v + noise / len(p)) if v else 0.0
                    m, v = m + w * (np.mean(p) - m), v * (1 - w)
            else:
                m, v = float(np.mean(p)) if p else 0.0, noise / max(1, len(p))
            out[i] = (float(m), float(v))
        return out[i]

    for i in sorted(
        board.configurations, key=lambda i: board.configurations[i]["time"]
    ):  # a parent before its children
        if all(c in board.components for c, _ in board.configurations[i]["theta"].values()):
            of(i)
    return out


# ==================== the agent
def joins(a):
    return not {"join", "change"} & set(a.without)


class Agent:
    """One process on one core. At each step it calls the model if it is the moment for a call; if not, it tests one change."""

    def __init__(self, k, a):
        self.k = k
        self.a = a
        self.rng = random.Random(a.seed * 100_003 + k)
        self.start = a.begun
        self.end = self.start + 60 * a.minutes
        self.off = set(a.without)
        self.mark = math.inf
        self.joined = False
        # apart: this agent reads the first tests of all the algorithms, and only its own changes and tests
        self.board = Board(os.path.join(a.folder, "board"), k)
        self.ledger = Record(os.path.join(a.folder, "ledger"), a.first, k)
        self.apart = self.board, self.ledger
        self.recording = read_recording(a)
        self.came = 0

    def left(self):
        return max(5, self.end - time.time() + 30)

    def log(self, **x):
        x = dict(agent=self.k, minutes=round((time.time() - self.start) / 60, 2), **x)
        with open(os.path.join(self.a.folder, f"agent-{self.k:04d}.jsonl"), "a") as f:
            f.write(json.dumps(x) + "\n")

    def take_file(self, path):
        """True for the one agent that creates it."""
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL))
            return True
        except FileExistsError:
            return False

    # -------------------- Write: the calls of the model
    def due_call(self):
        """(number, slot) of a call, if this is the moment for one. The calls left are spread over half of the time left: the
        number at once is the calls left times the mean time of an answer, over that half. Before the first answer, the time
        since the start is used in its place."""
        if self.a.recording:
            return None
        d = os.path.join(self.a.folder, "calls")
        os.makedirs(d, exist_ok=True)
        there = set(os.listdir(d))
        waiting = sum(f.startswith("slot") for f in there)
        given = sum(f[0] == "0" for f in there)
        left = self.a.calls - given
        now = time.time()
        t = [c["seconds"] for c in self.ledger.calls]
        mean = float(np.mean(t)) if t else now - self.start
        at_once = max(1, math.ceil(2 * left * mean / max(1.0, self.end - now)))
        if left <= 0 or waiting >= at_once:
            return None
        slots = (os.path.join(d, f"slot{i}") for i in range(at_once) if f"slot{i}" not in there)
        slot = next((f for f in slots if self.take_file(f)), None)
        numbers = (os.path.join(d, f"{i:05d}") for i in range(self.a.calls) if f"{i:05d}" not in there)
        number = slot and next((f for f in numbers if self.take_file(f)), None)
        if slot and not number:
            os.remove(slot)
        return (number, slot) if number else None

    def free(self, slot):
        """The slot is given back once: afterwards the file of that name may be another agent's."""
        self.slot = None
        try:
            os.remove(slot)
        except FileNotFoundError:
            pass

    def ask(self, prompt, number, slot):
        """[(description, code)], one for each block of code in the answer. A call that fails goes back to the swarm: None."""
        q = dict(
            model=self.a.model,
            messages=[dict(role="user", content=prompt)],
            seed=self.a.seed * 10**6 + int(os.path.basename(number)),
            max_tokens=self.a.max_tokens,
        )
        q.update(json.loads(self.a.request))
        q = {k: v for k, v in q.items() if v is not None}
        urls = self.a.url.split(",")
        url = urls[int(os.path.basename(slot)[4:]) % len(urls)]
        address = url.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if os.environ.get("SWARMREFINE_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["SWARMREFINE_API_KEY"]
        t = time.time()
        try:
            req = urllib.request.Request(address, json.dumps(q).encode(), headers)
            r = json.load(urllib.request.urlopen(req, timeout=max(30, self.end - time.time())))
            answer = r["choices"][0]["message"].get("content") or ""
        except Exception as e:
            os.remove(number)
            self.free(slot)
            self.log(event="call failed", error=repr(e)[:200])
            if self.take_file(os.path.join(self.a.folder, "call-failed")):  # said once; the log has them all
                print(
                    f"a call to {address} failed and will be repeated: {e!r}"[:300],
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(5)
            return None
        self.free(slot)
        self.log(
            event="call",
            number=int(os.path.basename(number)),
            seconds=time.time() - t,
            usage=r.get("usage"),
            finish=r["choices"][0].get("finish_reason"),
            prompt=prompt,
            answer=answer,
        )
        found = re.split(r"```(?:python|Python)?[ \t]*\n(.*?)```", answer, flags=re.S)
        out = []
        for before, code in zip(found[::2], found[1::2]):
            d = re.findall(r"#\s*Description\s*:?\**[ \t]*(.+)", before + "\n" + code)
            out.append(((d[-1] if d else "no description").strip()[:200], code))
        return out

    def call(self, number, slot):
        """One call of the model, and the first test of what it wrote."""
        t = time.time()
        algorithm = "k" + os.path.basename(number)
        answers = self.ask(TASK.replace("{dim}", str(self.a.dim)) + "\n\n" + REQUEST, number, slot)
        if answers is None:
            return
        spent = time.time() - t
        score = None
        self.wrote = spent
        try:
            score = self.enter(answers, algorithm)
        except Exception as e:
            self.log(event="algorithm failed", id=algorithm, error=f"{type(e).__name__}: {e}"[:300])
        self.ledger.write(t="call", number=algorithm, score=score, seconds=spent, n=self.ledger.total)

    def enter(self, answers, algorithm):
        """The first test of an algorithm, which is repaired if it does not run. Its score, or None if it is discarded."""
        codes = components_of(code_of(answers)) if answers else {}
        if "run" not in codes:
            self.log(event="algorithm failed", id=algorithm, error=f"components {sorted(codes)}")
            return None
        codes = {p: c for p, c in codes.items() if p or c}
        asked = dict(codes)
        seen = {}

        def pack(codes):
            return program({p: (p, None) for p in codes}, {p: dict(code=c) for p, c in codes.items()})

        def run(program, seconds):
            t = time.time()
            out = measure(program, FIRST_TEST, min(self.left(), seconds, TEST_SECONDS))
            if isinstance(out, str):
                return out
            seen[program] = out, round(time.time() - t, 2)
            return float(np.mean(out))

        error = run(pack(codes), math.inf)
        if isinstance(
            error, str
        ):  # a repair takes, at most, the time that the model took to write the algorithm
            t = time.time()
            fixed = (
                None
                if "repair" in self.off
                else repair(codes, pack, run, error, min(self.left(), self.wrote))
            )
            self.log(
                event="repaired" if fixed else "algorithm failed",
                id=algorithm,
                error=error[:300],
                seconds=round(time.time() - t, 2),
            )
            if not fixed:
                return None
            codes = fixed[0]
        components = {
            # the id ends in 1 if a repair changed the component
            f"{algorithm}.{p or 'common'}.{int(codes[p] != asked[p])}": dict(
                algorithm=algorithm, part=p, code=c
            )
            for p, c in codes.items()
        }
        theta = {c["part"]: (i, None) for i, c in components.items()}
        out, took = seen[pack(codes)]
        for i, c in components.items():
            self.board.publish(i, kind="component", **c)
        self.board.publish(algorithm, kind="algorithm", desc=answers[0][0])
        i = identity(algorithm, theta)
        self.ledger.write(
            t="first test", id=i, j=0, f=[round(float(x), 5) for x in out], sec=took, algorithm=algorithm
        )
        self.board.publish(
            i,
            kind="configuration",
            agent=self.k,
            algorithm=algorithm,
            theta=theta,
            parent=None,
            gain=0.0,
            how="written",
        )
        self.log(event="published", algorithm=algorithm, score=float(np.mean(out)))
        return float(np.mean(out))

    def deliver(self):
        """With --recording: the recorded answers whose minute has come, each one published by the first agent that is there."""
        while (
            self.came < len(self.recording)
            and time.time() - self.start >= 60 * self.a.recording_scale * self.recording[self.came]["minute"]
        ):
            x = self.recording[self.came]
            self.came += 1
            os.makedirs(os.path.join(self.a.folder, "calls"), exist_ok=True)
            if not self.take_file(os.path.join(self.a.folder, "calls", f"{x['number']:05d}")):
                continue
            entry = [i for i in x["items"] if i["kind"] == "configuration"]
            for i in (i for i in x["items"] if i["kind"] != "configuration"):
                self.apart[0].publish(i["id"], **{k: v for k, v in i.items() if k not in ("id", "time")})
            for p in x["tests"]:
                self.apart[1].write(**p)
            for i in entry:
                self.apart[0].publish(i["id"], **{k: v for k, v in i.items() if k not in ("id", "time")})
                self.log(event="published", algorithm=i["algorithm"])
            self.log(event="call", number=x["number"], seconds=x["call"]["seconds"], prompt="", answer="")
            self.apart[1].write(t="call", **x["call"])

    # -------------------- Choose
    def look(self):
        """Reads what is new and estimates every configuration again."""
        self.deliver()
        self.ledger.read()
        self.board.read()
        self.estimates = estimates(self.board, self.ledger)
        self.best = {}  # {algorithm: its configuration of highest estimate}
        for i, (m, _) in self.estimates.items():
            s = self.board.configurations[i]["algorithm"]
            if s not in self.best or m > self.estimates[self.best[s]][0]:
                self.best[s] = i

    def choose(self, ids, rng):
        """Thompson sampling: a value is drawn for each one from the normal distribution of its estimate, and the highest wins."""
        if "choose" in self.off:
            return rng.choice(sorted(ids))
        return max(ids, key=lambda i: rng.gauss(self.estimates[i][0], math.sqrt(self.estimates[i][1])))

    # -------------------- Change, and the two moves of Join
    def values(self, theta, p):
        """The values of the parameters of a component."""
        return theta[p][1] or values_of(self.board.components[theta[p][0]]["code"])

    def change(self, theta):
        """One parameter, any of them with the same chance, times 2^r or 2^-r, with r uniform in (0, 1)."""
        all_ = [(p, k) for p in theta for k in range(len(self.values(theta, p)))]
        if not all_:
            return theta
        p, k = self.rng.choice(all_)
        xs = list(self.values(theta, p))
        x = xs[k]
        d = self.rng.choice((-1, 1))
        by = d * math.log(2) * self.rng.uniform(0, 1)
        if x == 0 or abs(math.log(abs(x)) + by) > math.log(1e9):
            return theta
        y = max(1, round(x * math.exp(by))) if type(x) is int else x * math.exp(by)
        if y == x and type(x) is int:  # an integer moves by one at least
            y = x + d
        if type(x) is int and y < 1:
            return theta
        xs[k] = y
        return {**theta, p: (theta[p][0], tuple(xs))}

    def crossover(self, algorithm, i, theta):
        """Some components of another configuration, with their values."""
        others = [
            j for j in self.estimates if j != i and self.board.configurations[j]["algorithm"] == algorithm
        ]
        if not others:
            return None
        o = self.board.configurations[self.choose(others, self.rng)]["theta"]
        differ = [p for p in theta if o[p] != theta[p]]
        if not differ:
            return None
        return {**theta, **{p: o[p] for p in self.rng.sample(differ, self.rng.randint(1, len(differ)))}}

    def difference(self, algorithm, i, theta):
        """All the parameters move together, by a part of the ratio between two other configurations, towards the better one."""
        same = [
            j
            for j in self.estimates
            if j != i
            and self.board.configurations[j]["algorithm"] == algorithm
            and all(self.board.configurations[j]["theta"][p][0] == theta[p][0] for p in theta)
        ]
        if len(same) < 2:
            return None
        hi, lo = sorted(self.rng.sample(same, 2), key=lambda j: -self.estimates[j][0])
        f = self.rng.random()
        new = dict(theta)

        def scaled(v, by):
            return max(1, round(v * math.exp(by))) if type(v) is int else v * math.exp(by)

        for p in theta:
            x = self.values(theta, p)
            h = self.values(self.board.configurations[hi]["theta"], p)
            l = self.values(self.board.configurations[lo]["theta"], p)
            if h != l:
                xs = (scaled(v, f * math.log(a / c)) if a * c > 0 else v for v, a, c in zip(x, h, l))
                new[p] = theta[p][0], tuple(xs)
        return new

    # -------------------- the test of a change
    def test(self, i, algorithm, theta, j):
        """The score of a configuration on instance j; None if it fails."""
        t = time.time()
        out = measure(program(theta, self.board.components), CHANGES + j, min(self.left(), TEST_SECONDS))
        if isinstance(out, str):
            if (
                self.left() >= TEST_SECONDS
            ):  # else the end of the run cut the test, which says nothing of the configuration
                self.ledger.write(t="failure", id=i, agent=self.k)
            return None
        x = dict(
            t="test",
            id=i,
            algorithm=algorithm,
            i=j,
            agent=self.k,
            mean=round(float(out.mean()), 6),
            sec=round(time.time() - t, 2),
        )
        self.ledger.write(**x)
        return x["mean"]

    def instance(self, parent):
        """With n instances on which the parent was tested, one of them with probability n / (n + 1), else a new one."""
        have = list(self.ledger.scores.get(parent, {}))
        n = len(have)
        if not self.a.always_new and self.rng.randrange(n + 1) < n:
            return self.rng.choice(have)
        return self.rng.choice([j for j in range(self.ledger.total + n + 1) if j not in have])

    def decide(self, i, gains, ok):
        """Writes the decision on a change. True for the one agent that does: once they have joined, two may test the same one."""
        alone = not self.joined
        if not self.take_file(
            os.path.join(self.ledger.folder, f"{i}.{self.k}.settled" if alone else i + ".settled")
        ):
            return False
        self.ledger.write(
            t="decision",
            id=i,
            **({"agent": self.k} if alone else {}),
            ok=ok,
            gain=round(max(0.0, float(np.mean(gains))) if gains else 0.0, 6),
            n=len(gains),
        )
        return True

    def refine(self):
        """One change: chosen, tested against its parent on one instance, and accepted if its score is higher."""
        L = self.ledger
        algorithm = self.board.configurations[self.choose(sorted(self.best.values()), self.rng)]["algorithm"]
        same = [j for j in self.estimates if self.board.configurations[j]["algorithm"] == algorithm]
        parent = self.choose(same, self.rng)
        old = self.board.configurations[parent]["theta"]
        if (
            self.joined
        ):  # crossover and difference move, in random order; the second one only if the first is not possible
            moves = self.a.moves.split(",")
            tried = (
                (k, getattr(self, k)(algorithm, parent, old)) for k in self.rng.sample(moves, len(moves))
            )
            kind, new = next(((k, theta) for k, theta in tried if theta), ("", old))
        else:
            kind, new = "change", old if "change" in self.off else self.change(old)
        i = identity(algorithm, new)
        if new == old or i in L.scores or i in self.board.configurations:
            time.sleep(0.1)
            return
        j = self.instance(parent)
        # what somebody has already tested of the parent on this instance serves
        fine = (
            j in L.scores.get(parent, {}) or self.test(parent, algorithm, old, j) is not None
        ) and self.test(i, algorithm, new, j) is not None
        gains = [
            float(np.mean(list(s.values()))) - float(np.mean(list(L.scores[parent][k].values())))
            for k, s in L.scores.get(i, {}).items()
            if k in L.scores.get(parent, {})
        ]
        gains = [round(g, 9) for g in gains]
        L.write(
            t="change", id=i, algorithm=algorithm, theta=new, parent=parent, agent=self.k, **{"from": old}
        )
        if not fine:
            if i in L.failed:  # else the end of the run cut the test, and nothing is decided
                self.decide(i, [], False)
        elif min(gains) <= 0:
            self.decide(i, gains, False)
        elif self.decide(i, gains, True):
            item = dict(
                kind="configuration",
                agent=self.k,
                algorithm=algorithm,
                theta=new,
                parent=parent,
                gain=float(np.mean(gains)),
                how=kind,
            )
            if not self.joined:  # in a file of its own: apart, two agents may accept the same change
                self.board.publish(f"{i}.{self.k}", id=i, **item)
            else:
                self.board.publish(i, **item)

    # -------------------- Join
    def offer(self, algorithm):
        """What the agent brings to the common record: the initial configuration of the selected algorithm and its own best one."""
        initial = [
            i
            for i, x in self.board.configurations.items()
            if x["algorithm"] == algorithm and x["parent"] is None
        ]
        if "pooling" in self.off:
            return initial + self.selected["line"]
        return initial + [self.best[algorithm]] * (algorithm in self.best)

    def join(self):
        """From the agent's own record to the common one. Each configuration is tested once more when it enters."""
        with open(os.path.join(self.a.folder, "selected.json")) as f:
            self.selected = json.load(f)
        algorithm = self.selected["algorithm"]
        mine = self.board
        common = os.path.join(self.a.folder, "common")
        if "pooling" in self.off and self.selected["agent"] is not None:
            # the configurations of that agent, which this one did not read while apart
            line = Board(os.path.join(self.a.folder, "board"), self.selected["agent"])
            mine.configurations.update(line.read().configurations)
        board = Board(os.path.join(common, "board"))
        ledger = Record(os.path.join(common, "ledger"), self.a.first)
        board.components = mine.components
        board.algorithms = mine.algorithms
        for i in dict.fromkeys(self.offer(algorithm)):
            if self.take_file(os.path.join(ledger.folder, i + ".put")):
                x = mine.configurations[i]
                out = measure(
                    program(x["theta"], mine.components), FIRST_TEST, min(self.left(), TEST_SECONDS)
                )
                if not isinstance(out, str):
                    ledger.write(
                        t="first test", id=i, j=0, f=[round(float(v), 5) for v in out], algorithm=algorithm
                    )
                    board.publish(
                        i,
                        kind="configuration",
                        agent=self.k,
                        algorithm=algorithm,
                        theta=x["theta"],
                        parent=None,
                        gain=0.0,
                        how="put",
                    )
        self.board = board
        self.ledger = ledger
        self.joined = True
        self.log(event="joined", algorithm=algorithm)

    # -------------------- the life of an agent
    def step(self):
        got = None
        try:
            if self.mark == math.inf and os.path.exists(os.path.join(self.a.folder, "mark.json")):
                self.mark = time.time()
            if (
                not self.joined and time.time() >= self.mark
            ):  # every answer has been tested: it waits for the selection
                self.slot = None
                if os.path.exists(os.path.join(self.a.folder, "selected.json")):
                    self.look()
                    self.join()
                else:
                    time.sleep(1)
                return
            self.slot = None
            self.look()
            got = self.due_call()
            self.slot = got and got[1]
            if got:
                self.call(*got)
            elif self.best:
                self.refine()
            else:
                time.sleep(1)
        except Exception:  # whatever happens, the agent goes on
            self.log(event="AGENT ERROR", error=traceback.format_exc()[-1500:])
            time.sleep(1)
            if self.slot:
                os.remove(got[0])
                self.free(got[1])

    def live(self):
        while time.time() < self.end:
            self.step()
        self.log(event="ended")


# ==================== recorded answers
def read_recording(a):
    """The answers of an earlier run, in the order in which they came, or [] if the run calls the model."""
    if not a.recording:
        return []
    with gzip.open(a.recording, "rt") as f:
        recording = json.load(f)
    if recording["dim"] != a.dim:
        sys.exit(
            f"{a.recording} was made in {recording['dim']} dimensions, so it needs --dim {recording['dim']}"
        )
    xs = recording["answers"][: a.calls]
    if "repair" in a.without:
        # the text that the model wrote for a component ends in .0, and the one that a repair made run in .1
        for x in xs:
            if any(i["kind"] == "component" and i["id"].endswith(".1") for i in x["items"]):
                x["items"], x["tests"] = [], []
    for x in xs:
        for i in x["items"]:
            if i["kind"] == "configuration":  # JSON has no tuples
                i["theta"] = {p: tuple(c) for p, c in i["theta"].items()}
    if a.recording_share == 0.5:
        return xs
    # The calls spread over another share of the time left: the minute at which each one was made moves, and the time of its
    # answer stays.
    out = []
    T = a.minutes / a.recording_scale
    for x in xs:
        d = x["call"]["seconds"] / 60
        asked = T * (1 - max(0.0, 1 - (x["minute"] - d) / T) ** (2 * a.recording_share))
        if asked <= LAST_CALL * T:
            out.append(dict(x, minute=asked + d))
    return sorted(out, key=lambda x: x["minute"])


# ==================== the two selections, Compare among them
def comparison_test(x):
    code, j = x
    return measure(code, COMPARISONS + j if COMPARISONS + j < CHANGES else FAR + j, TEST_SECONDS)


def sequential_halving(pool, codes):
    """(order of the programs, best first; their scores). In every round those left are tested on as many new instances as in all
    the rounds before, the same for all, and the half with the highest means goes on. A test that fails counts as 0."""
    left = list(range(len(codes)))
    seen = [[] for _ in codes]
    n = 1
    order = []
    while True:
        jobs = [(k, j) for k in left for j in range(len(seen[k]), n)]
        for (k, _), o in zip(jobs, pool.map(comparison_test, [(codes[k], j) for k, j in jobs])):
            seen[k].append(0.0 if isinstance(o, str) else float(o.mean()))
        left.sort(key=lambda k: -np.mean(seen[k]))
        if len(left) == 1:
            return left + order, seen
        keep = (len(left) + 1) // 2
        order = left[keep:] + order
        left = left[:keep]
        n *= 2


def best_agent(a, board, algorithm):
    """(agent, what it accepted) of the selected algorithm: the agent whose best configuration of it is highest by its own record.
    Only --without pooling uses it, but every run computes it, so that the selection takes the same time in both."""
    L = [
        json.loads(l)
        for f in sorted(glob.glob(os.path.join(a.folder, "ledger", "*.jsonl")))
        for l in open(f)
        if l.endswith("\n")
    ]
    mine = {}  # of every algorithm, because the variance of one test comes from all that the agent tested
    for f in glob.glob(os.path.join(a.folder, "board", "*.item")):
        with open(f, "rb") as h:
            x = pickle.load(h)
        if x["kind"] == "configuration" and x["parent"] is not None:
            mine.setdefault(x["agent"], {})[x["id"]] = x
    initial = {i: x for i, x in board.configurations.items() if x["parent"] is None}
    best = {}
    for k, own in mine.items():
        ids = [i for i, x in own.items() if x["algorithm"] == algorithm]
        if not ids:
            continue
        rec = Record(os.path.join(a.folder, "ledger"), a.first, k)
        for x in L:
            rec.take(x)
        est = estimates(
            argparse.Namespace(components=board.components, configurations={**initial, **own}), rec
        )
        best[k] = max((est[i][0] for i in ids if i in est), default=-1.0)
    lead = max(best, key=lambda k: (best[k], -k)) if best else None
    return lead, sorted(i for i, x in mine.get(lead, {}).items() if x["algorithm"] == algorithm)


def judge(a):
    """The process beside the agents. It selects the algorithm that they refine together and, when the time ends, the result."""
    board = Board(os.path.join(a.folder, "board"), earliest=True)
    rec = Record(os.path.join(a.folder, "ledger"), 9999)
    start = a.begun
    mark = math.inf
    selected = os.path.join(a.folder, "selected.json")

    def save(configuration, name):
        code = assemble(program(configuration["theta"], board.components), "Algorithm")
        write(os.path.join(a.folder, name), code.encode())

    def best():
        """The best configuration of each algorithm, the estimates, and the other configurations; both lists by their estimates."""
        board.read()
        rec.read()
        est = estimates(board, rec)
        top = {}
        for i, (m, _) in est.items():
            s = board.configurations[i]["algorithm"]
            if s not in top or m > est[top[s]][0]:
                top[s] = i
        order = sorted(est, key=lambda i: -est[i][0])
        return (
            sorted(top.values(), key=lambda i: -est[i][0]),
            est,
            [i for i in order if i not in top.values()],
        )

    def comparison(ids):
        with cf.ProcessPoolExecutor(a.comparison_workers, mp_context=mp.get_context("spawn")) as pool:
            return sequential_halving(
                pool, [program(board.configurations[i]["theta"], board.components) for i in ids]
            )

    together = []  # the board and the record that the agents share once they have joined

    def highest(top, est):
        """The configuration that SwarmRefine returns without Compare, and its estimate: the highest one of the common record or,
        while there is none, of what the agents have apart."""
        folder = os.path.join(a.folder, "common")
        if not together and os.path.isdir(os.path.join(folder, "board")):
            together[:] = Board(os.path.join(folder, "board")), Record(os.path.join(folder, "ledger"), 9999)
            together[0].components = board.components
        shared = estimates(together[0].read(), together[1].read()) if together else {}
        if not shared:
            return board.configurations[top[0]], est[top[0]]
        i = max(shared, key=lambda i: shared[i][0])
        return together[0].configurations[i], shared[i]

    expected = len(read_recording(a)) if a.recording else a.calls
    shown = 0
    while (
        len(glob.glob(os.path.join(a.folder, "done", "????"))) < a.total
        and time.time() < start + 60 * a.minutes + 120
    ):
        time.sleep(max(0.1, min(5, mark - time.time())) if not os.path.exists(selected) else 5)
        top, est, _ = best()
        if joins(a) and mark == math.inf and len(rec.calls) >= expected:
            # every answer has come and has been tested, and repaired or discarded if it did not run
            mark = time.time()
            said = dict(minutes=round((mark - start) / 60, 2), calls=len(rec.calls))
            write(os.path.join(a.folder, "mark.json"), json.dumps(said).encode())
        if top and time.time() >= mark and not os.path.exists(selected):
            t = time.time()
            order, _ = comparison(top)
            algorithm = board.configurations[top[order[0]]]["algorithm"]
            lead, line = best_agent(a, board, algorithm)
            said = dict(
                algorithm=algorithm,
                agent=lead,
                line=line,
                leader_by_estimate=board.configurations[top[0]]["algorithm"],
                compared=len(top),
                seconds=round(time.time() - t, 1),
                minutes=round((t - start) / 60, 2),
            )
            write(selected, json.dumps(said).encode())
        if top:
            x, (m, v) = highest(top, est)
            save(x, "best_algorithm.py")
            records = [rec] + together[1:]
            said = dict(
                minutes=round((time.time() - start) / 60, 2),
                score=round(m, 4),
                error=round(math.sqrt(v), 4),
                algorithm=x["algorithm"],
                algorithms=len(top),
                changes=sum(len(r.decided) for r in records),
                tests=sum(r.total for r in records),
                calls=len(rec.calls),
            )
            with open(os.path.join(a.folder, "progress.jsonl"), "a") as h:
                h.write(json.dumps(said) + "\n")
            if said["minutes"] >= shown:
                shown = int(said["minutes"]) + 1
                print(
                    f"minute {said['minutes']:.1f}: {said['calls']} of {expected} answers tested, {said['algorithms']} algorithms run,"
                    f" {said['tests']} tests, highest estimated score {said['score']:.4f}",
                    flush=True,
                )
    top, est, more = best()
    if not top:
        return
    save(highest(top, est)[0], "best_algorithm.py")
    # Compare: the best configuration of each algorithm, as many others with the highest estimates, and up to as many as all
    # these from the common record
    top += more[: len(top)]
    added = []
    t = time.time()
    if joins(a) and os.path.exists(selected):
        common = Board(os.path.join(a.folder, "common", "board"))
        common.components = board.components
        je = estimates(common.read(), Record(os.path.join(a.folder, "common", "ledger"), 9999).read())
        added = [i for i in sorted(je, key=lambda i: -je[i][0]) if i not in top][: len(top)]
        board.configurations.update({i: common.configurations[i] for i in added})
        est.update({i: je[i] for i in added})
        top += added
    print(f"final comparison of {len(top)} configurations", flush=True)
    order, seen = comparison(top)
    i = top[order[0]]
    x = board.configurations[i]
    save(x, "final_algorithm.py")
    said = dict(
        id=i,
        algorithm=x["algorithm"],
        theta=x["theta"],
        tests=seen,
        order=order,
        estimates=[est[j] for j in top],
        ids=top,
        common=len(added),
        seconds=round(time.time() - t, 1),
    )
    write(os.path.join(a.folder, "final.json"), json.dumps(said).encode())


def agent(k, a):
    Agent(k, a).live()
    os.makedirs(os.path.join(a.folder, "done"), exist_ok=True)
    write(os.path.join(a.folder, "done", f"{k:04d}"), b"")


# ==================== the command
def arguments(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m swarmrefine.swarm",
        description="A model proposes algorithms and a swarm of agents refines them.",
    )
    ap.add_argument("--folder", required=True, help="new folder of the run")
    ap.add_argument(
        "--agents", type=int, required=True, help="processes of the swarm, one for each core; 3 or more"
    )
    ap.add_argument(
        "--calls", type=int, default=100, help="calls to the model, or answers taken from the recording"
    )
    ap.add_argument(
        "--minutes", type=float, default=39, help="time of the search; the final comparison comes after it"
    )
    ap.add_argument("--dim", type=int, default=5, help="dimension of the functions")
    ap.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group(
        "the model, behind an OpenAI-compatible server (its key, if it needs one, in SWARMREFINE_API_KEY)"
    )
    g.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="address of the server; several, with commas, share the calls",
    )
    g.add_argument("--model", default="", help="name of the model in the server")
    g.add_argument("--max-tokens", type=int, default=16384, help="limit of an answer")
    g.add_argument(
        "--request", default="{}", help="more fields of the request, as JSON: '{\"temperature\": 0.6}'"
    )
    g = ap.add_argument_group("recorded answers, in the place of the model")
    g.add_argument(
        "--recording",
        default="",
        help="file with the answers of an earlier run; each one arrives at its minute",
    )
    g.add_argument(
        "--recording-scale", type=float, default=1.0, help="its minutes times this: 0.1 for a short trial"
    )
    g.add_argument(
        "--recording-share",
        type=float,
        default=0.5,
        help="share of the time left for the calls; 0: all at the start",
    )
    g = ap.add_argument_group("SwarmRefine without some piece, for the ablations")
    g.add_argument("--without", default="", help="with commas, any of: " + ", ".join(PIECES))
    g.add_argument(
        "--moves", default="difference,crossover", help="moves of the agents once they have joined"
    )
    g.add_argument(
        "--always-new", type=int, default=0, help="1: every test on an instance that is new for the parent"
    )
    g = ap.add_argument_group("a swarm over several machines that share the folder")
    g.add_argument("--total", type=int, default=0, help="agents of all the machines")
    g.add_argument("--first", type=int, default=0, help="number of the first agent of this one")
    g.add_argument("--judge", type=int, default=1, help="1 in one machine, 0 in the others")
    g.add_argument(
        "--comparison-workers",
        type=int,
        default=0,
        help="processes of the two selections; 0: as many as agents",
    )
    a = ap.parse_args(argv)
    a.total = a.total or a.agents
    a.comparison_workers = a.comparison_workers or a.agents
    if a.total < 3:
        sys.exit(f"SwarmRefine needs at least 3 agents, got {a.total}")
    if not a.model and not a.recording:
        sys.exit("--model or --recording is needed")
    a.without = [p for p in a.without.split(",") if p]
    if not set(a.without) <= set(PIECES):
        sys.exit(f"--without takes {', '.join(PIECES)}, got {', '.join(a.without)}")
    if a.recording and not os.path.exists(a.recording):
        sys.exit(f"there is no file {a.recording}")
    if not a.moves or not set(a.moves.split(",")) <= {"difference", "crossover"}:
        sys.exit("--moves: difference, crossover")
    try:
        dict(**json.loads(a.request))
    except (TypeError, ValueError):
        sys.exit(f"--request is not a JSON object: {a.request}")
    read_recording(a)  # it stops here if it was made in another dimension
    return a


def start(a):
    """The folder of the run, with its arguments, which check.py reads."""
    os.environ["SWARMREFINE_DIM"] = str(a.dim)
    os.makedirs(a.folder, exist_ok=True)
    if os.path.exists(os.path.join(a.folder, f"config-{a.first}.json")):
        sys.exit(f"{a.folder} holds another run")
    a.begun = time.time()
    digest = hashlib.sha256(open(a.recording, "rb").read()).hexdigest() if a.recording else ""
    with open(os.path.join(a.folder, f"config-{a.first}.json"), "w") as f:
        json.dump(dict(vars(a), recording_sha256=digest), f)


def in_a_group(work, *args):
    """An agent or the judge, at the head of a process group that holds the programs it runs, so that they stop together."""
    os.setpgid(0, 0)
    work(*args)


def main():
    if any(os.environ.get(k) != v for k, v in FIXED.items()):
        # One thread for each agent, and the same hash() of a string in every process: a program that goes over a set of
        # strings would otherwise change from one process to the next. Python reads both when it starts.
        os.execve(
            sys.executable,
            [sys.executable, "-m", "swarmrefine.swarm", *sys.argv[1:]],
            {**os.environ, **FIXED},
        )
    # under srun it starts blocked, and a pool would not close
    signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD])
    a = arguments()
    start(a)
    ps = [mp.Process(target=in_a_group, args=(agent, k, a)) for k in range(a.first, a.first + a.agents)]
    if a.judge:
        ps.append(mp.Process(target=in_a_group, args=(judge, a)))
    for p in ps:
        p.start()

    def stop(*_):
        for p in ps:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):  # it has ended, or it is starting and has no group yet
                p.kill()
        sys.exit("stopped")

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(s) != signal.SIG_IGN:  # nohup ignores SIGHUP
            signal.signal(s, stop)
    for p in ps:
        p.join()
    if a.judge:
        final = os.path.join(a.folder, "final_algorithm.py")
        if not os.path.exists(final):
            sys.exit("no algorithm of the model runs: see agent-*.jsonl in the folder of the run")
        print(final)


if __name__ == "__main__":
    main()
