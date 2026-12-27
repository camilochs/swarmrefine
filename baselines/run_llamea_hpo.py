"""One run of LLaMEA-HPO (arXiv 2410.16309, Algorithm 1, (1+1) form) on LLaMEA 1.7.1, against a local model server.

Authors' code: LLaMEA 1.7.1, commit ad55d36, MIT license, https://github.com/XAI-liacs/LLaMEA
  From LLaMEA: the loop (but for ties, 12), the parsing of the answer and of the configuration space, and the
  history in the prompt. From its examples/black-box-opt-with-HPO.py: the role, task, example, format and
  feedback prompts, the SMAC scenario, the target function, the short run that looks for code errors, the
  final evaluation and the feedback sentence. The (1+1) elitist form is that of the paper's Algorithm 1 and
  of the paper's published code (Zenodo 14917719, run_BBOB_HPO.py); today's example and the "hpo" preset
  are (5+5).
Ours: this file and bbob_eval.py. SwarmRefine is the system these runs are compared with.

DIFFERENCES from the authors' code, and whom each favours
  1  One sentence naming the modules allowed, and the check that enforces it: the same for LLaMEA and
     SwarmRefine. Favours neither.
  2  Our model, each request with its own seed, as for LLaMEA. Favours neither.
  3  The example's test for a missing space ("_configspace" not in solution.keys()) cannot run at this commit.
     It is read as solution.configspace is None, so a program with a space is tuned. Favours LLaMEA-HPO.
  4  SMAC is driven by ask and tell with --workers processes (4; the example uses one), so up to that many
     trials are chosen before earlier results are known. A run cannot be repeated exactly. Whom it favours is
     unknown: with a target of zero cost, 2,000 trials tried 438 configurations with one trial at a time and
     481 with four (one draw each). --workers 1 is the example's way. A space with fewer than 100
     configurations (a chosen threshold) is tuned one trial at a time. With four, SMAC 2.4.1's ask() did not
     return for spaces of 1 to 3 configurations; with no more trials at once than configurations it ended,
     but for 2 to 4 it found the best one in 3 to 7 of 10 seeds, against 10 of 10 one at a time (invented
     costs). Favours LLaMEA-HPO.
  5  A trial is cut after --trial-limit seconds and costs 1 (AOCC 0); a program whose tuning, or final
     evaluation, passes --program-limit fails. The example has no trial limit. Against LLaMEA-HPO for slow
     configurations; without it one hung trial ends the run.
  6  The class is loaded and the final evaluation made by bbob_eval.py (separate processes, numpy and random
     seeded with the run's seed), as for LLaMEA; trials seed both too. The example seeds numpy only.
     Favours neither.
  7  The values of the best configuration are written as plain Python numbers, also in the feedback.
     Favours neither.
  8  LLaMEA at commit ad55d36 is newer than the version of the LLaMEA-HPO paper. Unknown.
  9  A second reading of the space, only when LLaMEA's finds none: the last dictionary after "space:" (bold,
     inline or in any fence), if ConfigSpace accepts it and every key is an argument of __init__ (not budget
     or dim). In this reading and the third, if the dictionary holds no tuple, a list of exactly two numbers,
     the first smaller, is read as a range (of integers if both are integers, else of reals; non-finite
     numbers or beyond 1e15 stay choices). Other lists stay lists of choices. evals.jsonl counts them
     ("lists read as ranges"). LLaMEA's own reading is not touched. Favours LLaMEA-HPO.
  10 A program without a space is scored with its own default values and the model is told, with the paper's
     sentence: in its feedback and, when it is not the parent, in a history line of every later prompt, as in
     the paper's loop (today's example builds the sentence and never sends it). Favours LLaMEA-HPO.
  11 After a stop and --resume, the runs of the program that was cut are counted (programs/pNNN.runs); its
     processor seconds are not. Favours neither.
  12 The loop is Algorithm 1 as printed (lines 14 and 16): a program with an error has the lowest score, and
     the offspring becomes the best if its score is greater than OR EQUAL. So while nothing has run, the
     newest failed program is the parent, with its own feedback, and a failed program never replaces one that
     runs. This differs from the paper's code (LLaMEA 0.9.3: a failed program replaces even a working best,
     and the feedback in the prompt is always the first program's) and from LLaMEA 1.7.1 (the older of two
     equals stays). Unknown whom it favours.
  13 A third reading of the space, only when the second finds none: the last dictionary anywhere in the answer
     that ConfigSpace accepts, with written values only, every key an argument of __init__ and at least one
     that can vary. Lists of two numbers are read as in 9. Favours LLaMEA-HPO.
  14 If SMAC finds the space used up while asked (ConfigurationSpaceExhaustedException), asking ends, the
     trials in flight are told and the best configuration is used (evals.jsonl: "space used up"). SMAC up to
     2.3.1 did this itself; 2.4.0 and 2.4.1 raise and the authors' path does not catch it. The paper's runs
     use 2.4.1, the version locked at that commit. Favours LLaMEA-HPO.
  15 A program whose space came from the second or third reading and that fails in the tuning or the final
     runs is scored with its default values and the model is told the sentence of 10, as the authors' code
     does with a program without a space (evals.jsonl: "fell back", with the error). A program read by
     LLaMEA's reading fails as in the authors' code, and so does one that fails in the short first run. A
     failure of the evaluator itself stops the run. Favours LLaMEA-HPO.
  16 After tuning, the program runs as class Assembled (its own class with the best values as defaults), so an
     error from the final runs names Assembled where the authors' code names the program's class. Favours
     neither as far as we know.
  17 bbob_eval.py fills with zeros the arrays that a program creates without values. Our runs of LLaMEA-HPO
     were made before it did, so here it does not (EMPTY_ARRAYS=keep): 43 of their 1,000 programs create such
     arrays. The final scoring fills them for every system. Unknown whom it favours.
As in the authors' code: SMAC may end its asking (StopIteration) before --trials trials.

The paper's published code against today's example, which is followed here
  Same: the SMAC scenario and its values, the target, the short first run, the final 24 x 3 x 3 runs, the
  feedback sentence and the space pattern.
  Prompts: the paper asks "# Name:" and "a name" instead of "# Description:", puts the format inside the task
  and repeats it in the feedback prompt, and puts the example program inside the task.
  A missing space: the paper's loop appends "with error: <MISSING>" to the history, so its model is told (10).
  Time: the paper's loop cuts a program, tuning included, at 3,600 s; here the limit is 4 h
  (--program-limit). Favours LLaMEA-HPO.

Limits: 60 s a trial (LLaMEA's 300 s for 216 runs on 16 workers is 22 s a run); 4 h a program for the tuning
and for the final runs each, only as a guard. SMAC gets min_budget and max_budget as in the example; the
intensifier of AlgorithmConfigurationFacade in SMAC 2.4.1 does not read them.

Run one run (the settings of the paper; seeds 60 to 69, one command for each):
  PYTHONHASHSEED=0 LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONPATH=/path/to/LLaMEA python run_llamea_hpo.py --port 8000 --run 60 --budget 100 --trials 2000 \
    --workers 4 --program-limit 14400 --model qwen3-coder-next --out runs/llamea-hpo-run60 --resume
PYTHONHASHSEED=0 fixes Python's hash seed, on which SMAC's choices depend (the authors' code leaves it free).
LOKY_MAX_CPU_COUNT=1 keeps SMAC's random forest on one thread. PYTHONPATH points to a checkout of LLaMEA at
that commit. Under Slurm's srun, put unblock.py before this file.

Writes into --out: config.json; llm_calls.jsonl; answers.jsonl (every prompt and answer); evals.jsonl (one
line per program: how the space was read, runs started, trials cut as "late", cpu_whole = processor seconds of
all its processes, of which cpu_of_trials and cpu_of_smac, the clock, and whose error: program, limit or
ours); programs/pNNN.py (each program that runs, with its best values as defaults); best.py and best.json;
done.jsonl (totals: calls, runs, processor hours, minutes); smac/, exp*/ and, after a resume, resumes.jsonl.
The paper: 100 programs a run, 2,000 trials, 4 workers, 10 runs."""

import argparse
import ast
import glob
import itertools
import json
import multiprocessing as mp
import os
import random
import re
import resource
import signal
import textwrap
import time
import traceback
import numpy as np
import openai
from ConfigSpace import ConfigurationSpace
from llamea import LLaMEA

os.environ["EMPTY_ARRAYS"] = "keep"  # difference 17; the processes of the evaluator read it

import bbob_eval as B
from run_llamea import LoggedLLM, append

IMPORTS = "Only these modules may be imported: numpy, math, random, statistics, itertools, operator, heapq, copy, collections, functools, typing, dataclasses, abc, bisect, enum, numbers, time."
ROLE_PROMPT = "You are a highly skilled computer scientist in the field of natural computing. Your task is to design novel metaheuristic algorithms to solve black box optimization problems."
TASK_PROMPT = textwrap.dedent(
    """
    The optimization algorithm should handle a wide range of tasks, which is evaluated on the BBOB test suite of 24 noiseless functions. Your task is to write the optimization algorithm in Python code. The code should contain an `__init__(self, budget, dim)` function with optional additional arguments and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.
    The func() can only be called as many times as the budget allows, not more. Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.
    """
    + IMPORTS
    + """

    In addition, any hyper-parameters the algorithm uses will be optimized by SMAC, for this, provide a Configuration space as Python dictionary (without the dim and budget parameters) and include all hyper-parameters in the __init__ function header.
    An example configuration space is as follows:

    ```python
    {
        "float_parameter": (0.1, 1.5),
        "int_parameter": (2, 10),
        "categoral_parameter": ["mouse", "cat", "dog"]
    }
    ```

    Give an excellent and novel heuristic algorithm including its configuration space to solve this task and also give it a one-line description, describing the main idea.
    """
)
FORMAT_PROMPT = textwrap.dedent("""
    Give the response in the format:
    # Description: <short-description>
    # Code: <code>
    # Space: <configuration_space>
    """)
EXAMPLE_PROMPT = textwrap.dedent("""
    An example of such code (a simple random search), is as follows:
    ```python
    import numpy as np

    class RandomSearch:
        def __init__(self, budget=10000, dim=10):
            self.budget = budget
            self.dim = dim

        def __call__(self, func):
            self.f_opt = np.inf
            self.x_opt = None
            for i in range(self.budget):
                x = np.random.uniform(func.bounds.lb, func.bounds.ub)

                f = func(x)
                if f < self.f_opt:
                    self.f_opt = f
                    self.x_opt = x

            return self.f_opt, self.x_opt
    ```
    """)
FEEDBACK_PROMPTS = [
    "Either refine or redesign to improve the solution (and give it a distinct one-line description)."
]
DIM = 5


class Late(BaseException):
    """A trial over its time. Not an Exception, so that the except of a program does not take it."""


def late(*_):
    raise Late()


def spent():
    """Processor seconds of this process, all its threads, and of the children it has waited for."""
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + c.ru_utime + c.ru_stime


def run_one(fid, iid, budget, config, seed, limit):
    """One run of the loaded class with a configuration: the AOCC of what it did, as in the target function
    of the authors' example (an error stops the run and what it had found counts)."""
    problem = B.get_problem(fid, iid, DIM)
    log = B.aoc_logger(budget, upper=1e2, triggers=[B.ioh_logger.trigger.ALWAYS])
    problem.attach_logger(log)
    np.random.seed(seed)
    random.seed(seed)
    note = None
    cpu = spent()
    signal.signal(signal.SIGALRM, late)
    signal.setitimer(signal.ITIMER_REAL, limit, 1.0)  # again each second, if the program swallows it
    try:
        B._ALG(budget=budget, dim=DIM, **config)(problem)
    except B.OverBudgetException:
        pass
    except Late:
        note = "late"
    except Exception as e:
        note = repr(e)[:200]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return (0.0 if note == "late" else float(B.correct_aoc(problem, log, budget))), note, spent() - cpu


def first_run():
    """The example's short run for code errors (f11, instance 1, 100 evaluations, the default values):
    an error is raised."""
    problem = B.get_problem(11, 1, DIM)
    log = B.aoc_logger(100, upper=1e2, triggers=[B.ioh_logger.trigger.ALWAYS])
    problem.attach_logger(log)  # ioh keeps no reference: unnamed, it crashes
    try:
        B._ALG(budget=100, dim=DIM)(problem)
    except B.OverBudgetException:
        pass
    except Exception as e:
        lines = [f.lineno for f in B.traceback.extract_tb(e.__traceback__) if f.filename == "<string>"]
        e.candidate_line = lines[-1] if lines else 0
        raise


def plain(config):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(config).items()}


# the sentence of the LLaMEA-HPO paper
MISSING = "The configuration space was not properly formatted or not present in your answer. The evaluation was done on the default configuration."


def arguments(code, name):
    """The names __init__ of the class takes, without self, budget and dim; None if it cannot be read."""
    try:
        cls = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.ClassDef) and n.name == name][-1]
        init = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"][-1]
    except (SyntaxError, IndexError):
        return None
    return {a.arg for a in init.args.posonlyargs + init.args.args + init.args.kwonlyargs} - {
        "self",
        "budget",
        "dim",
    }


def braces(text):
    """The text from the brace it starts with to the one that closes it, braces inside quotes and comments
    aside; None if none closes."""
    depth = 0
    for m in re.finditer(r"""#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|[{}]""", text):
        depth += {"{": 1, "}": -1}.get(m.group(), 0)
        if depth == 0:
            return text[: m.end()]
    return None


def ranges(space):
    """The dictionary with each list of two numbers, the first smaller, made a range (a tuple), and how
    many were; unchanged if it holds a tuple. A tuple of a whole number and a real would be read by
    ConfigSpace as whole numbers, so both are made reals. Numbers no range can hold (not finite, or beyond
    1e15) are left as choices."""
    if any(isinstance(v, tuple) for v in space.values()):
        return space, 0
    out, n = {}, 0
    for k, v in space.items():
        if (
            isinstance(v, list)
            and len(v) == 2
            and all(type(x) in (int, float) and abs(x) <= 1e15 for x in v)
            and v[0] < v[1]
        ):
            out[k] = tuple(v) if type(v[0]) is type(v[1]) else (float(v[0]), float(v[1]))
            n += 1
        else:
            out[k] = v
    return out, n


def second_reading(answer, code, name):
    """(space, None, lists read as ranges) from the last dictionary that follows "space" and a colon, in a
    fence or not; (None, why, 0) if there is none to take."""
    found = None
    for m in re.finditer(
        r"space[\s*_`]*:[\s*_]*(?:```[ \t]*\w*[\s]*|`)?(?:\w+\s*=\s*)?(?=\{)", answer, re.IGNORECASE
    ):
        found = braces(answer[m.end() :]) or found
    if found is None:
        return None, "no dictionary after 'space:'", 0
    try:
        written, n = ranges(eval(found, {"true": True, "false": False, "null": None}))
        space = ConfigurationSpace(written)
    except Exception as e:
        return None, f"ConfigSpace does not take it: {repr(e)[:150]}", 0
    takes = arguments(code, name)
    if takes is None:
        return None, "__init__ of the class cannot be read", 0
    if not list(space.keys()):
        return None, "the space is empty", 0
    if extra := sorted(set(space.keys()) - takes):
        return None, f"keys that __init__ does not take: {extra}", 0
    return space, None, n


def literal(node):
    """Whether this part of a dictionary is only written values: the third reading looks anywhere in the
    answer, so nothing there is run."""
    return all(
        isinstance(
            n, (ast.Expression, ast.Dict, ast.Tuple, ast.List, ast.Constant, ast.UnaryOp, ast.USub, ast.Load)
        )
        or (isinstance(n, ast.Name) and n.id in ("true", "false", "null"))
        for n in ast.walk(node)
    )


def third_reading(answer, code, name):
    """The last dictionary anywhere in the answer (returned by a function, say) that ConfigSpace takes,
    with keys that are all arguments of __init__ and one that can vary, and how many of its lists were
    read as ranges; (None, 0) if none."""
    takes, found, end, read = arguments(code, name) or set(), None, 0, 0
    for i, c in enumerate(answer):
        if c != "{" or i < end or (text := braces(answer[i:])) is None:
            continue
        try:
            tree = ast.parse(text, mode="eval")
            if not literal(tree):
                continue
            written, n = ranges(eval(text, {"true": True, "false": False, "null": None}))
            space = ConfigurationSpace(written)
        except Exception:
            continue
        if space and set(space.keys()) <= takes and any(h.size > 1 for h in space.values()):
            found, end, read = space, i + len(text), n
    return found, read


class SavedLLM(LoggedLLM):
    """LoggedLLM that keeps every prompt and answer whole (answers.jsonl) and, when LLaMEA's reading finds
    no configuration space, reads it a second and a third way."""

    def __init__(self, *a, answers, **k):
        super().__init__(*a, **k)
        self.answers = answers

    def query(self, session_messages, *a, **k):
        self.last = super().query(session_messages, *a, **k)
        append(
            self.answers,
            {
                "t": time.time(),
                "prompt": "\n".join(m["content"] for m in session_messages),
                "answer": self.last,
            },
        )
        return self.last

    def sample_solution(self, *a, **k):
        solution = super().sample_solution(*a, **k)
        read, why, lists = "theirs", None, 0
        if solution.configspace is None:
            solution.configspace, why, lists = second_reading(self.last, solution.code, solution.name)
            read = "second"
            if solution.configspace is None:
                solution.configspace, lists = third_reading(self.last, solution.code, solution.name)
                read, why = ("none", why) if solution.configspace is None else ("third", None)
        solution.add_metadata("space_reading", (read, why))
        solution.add_metadata("lists_as_ranges", lists)
        return solution


class Told(LLaMEA):
    """LLaMEA that, as the loop of the LLaMEA-HPO paper, says in every later prompt which programs had no
    configuration space. A parent says it in its feedback; the others get the paper's history line, since
    LLaMEA shows nothing else of them. Read from evals.jsonl, so a resumed run says it too."""

    def selection(self, parents, offspring):
        """Line 16 of the paper's Algorithm 1: the offspring wins if its score is greater than OR EQUAL.
        LLaMEA's sort is stable and puts parents first, so they are handed over the other way round."""
        return super().selection(offspring, parents)

    def initialize(self):
        """LLaMEA saves itself when built and at the end of each generation: without this save, a stop
        during the first child resumes from an empty population and writes a new parent."""
        super().initialize()
        self.pickle_archive()

    def construct_prompt(self, individuals, operator=None):
        messages = super().construct_prompt(individuals, operator)
        path = os.path.join(self.f.out, "evals.jsonl")
        parents = {i.metadata.get("program") for i in individuals}
        lines = [
            f"You already tried {r['name']}, with score: {r['aocc']} with error: {MISSING}"
            for r in map(json.loads, open(path) if os.path.exists(path) else [])
            if (r.get("space") == "none" or r.get("fell back"))
            and "aocc" in r
            and r["program"] not in parents
        ]
        if lines:
            mark = "\n\nThe selected solutions to update are:"
            assert messages[0]["content"].count(mark) == 1, "LLaMEA's prompt is not the one expected"
            messages[0]["content"] = messages[0]["content"].replace(mark, "\n" + "\n".join(lines) + mark)
        return messages


def whose(e):
    """Whose error: the program's, a time limit, or else ours."""
    if isinstance(e, TimeoutError):
        return "limit"
    in_program = any(f.filename == "<string>" for f in traceback.extract_tb(e.__traceback__))
    return (
        "program" if in_program or isinstance(e, SyntaxError) or str(e).startswith("Not allowed") else "ours"
    )


def fixed(code, name, params):
    """The program with these values as its defaults, under the class name Assembled."""
    return (
        code
        + f"\n\n_Designed = {name}\n\n\nclass Assembled(_Designed):\n    def __init__(self, budget, dim, **given):\n"
        f"        super().__init__(budget=budget, dim=dim, **{{**{params!r}, **given}})\n"
    )


def whole_cpu():
    """Processor seconds of this run so far: this process with all its threads, and every process under
    it, with the children each has already waited for (the pool's workers are children of the forkserver,
    which getrusage here does not see). Without /proc: this process and its waited children only."""
    if not os.path.isdir("/proc/self"):
        r = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        return sum(x.ru_utime + x.ru_stime for x in r)
    table = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        table[int(p)] = (int(f[1]), sum(map(int, f[11:15])))  # parent; utime, stime, cutime, cstime
    mine = {os.getpid()}
    while new := {p for p, v in table.items() if v[0] in mine} - mine:
        mine |= new
    return sum(table[p][1] for p in mine) / os.sysconf("SC_CLK_TCK")


class Evaluator:
    """A class, not a closure, so LLaMEA can pickle itself for a warm start."""

    def __init__(self, out, a, budget):
        self.out, self.budget = out, budget
        self.workers, self.trials, self.trial_limit, self.program_limit = (
            a.workers,
            a.trials,
            a.trial_limit,
            a.program_limit,
        )

    def tune(self, solution, pool, k, record):
        """The HPO of the example, asked and told with up to `workers` trials at once. Returns the best
        configuration."""
        from smac import AlgorithmConfigurationFacade, Scenario
        from smac.main.exceptions import ConfigurationSpaceExhaustedException
        from smac.runhistory.dataclasses import TrialValue

        args = list(itertools.product(range(1, 25), range(1, 4)))
        np.random.shuffle(args)
        scenario = Scenario(
            solution.configspace,
            name=f"p{k:03d}-{solution.name}",
            deterministic=False,
            min_budget=12,
            max_budget=200,
            n_trials=self.trials,
            instances=args,
            instance_features={str(x): [x[0]] for x in args},
            output_directory=os.path.join(self.out, "smac"),
        )

        def target(config, instance, seed=0):  # never called: the trials are run by the pool
            raise RuntimeError("not used")

        smac = AlgorithmConfigurationFacade(scenario, target, logging_level=30, overwrite=True)
        asked, told, running, begun, inside = 0, 0, [], time.time(), 0.0
        # difference 4: a small space one trial at a time; with four, ask() may not return
        at_once = 1 if solution.configspace.estimate_size() < 100 else self.workers
        while told < self.trials:
            while len(running) < at_once and asked < self.trials:
                t, c = time.time(), time.process_time()
                try:
                    info = smac.ask()
                except (
                    StopIteration,
                    ConfigurationSpaceExhaustedException,
                ) as e:
                    # difference 14: nothing more to ask; trials in flight are told below
                    record["space used up"] = isinstance(e, ConfigurationSpaceExhaustedException)
                    asked = self.trials
                    break
                finally:
                    inside += time.time() - t
                    record["cpu_of_smac"] += time.process_time() - c
                fid, iid = (int(x) for x in str(info.instance).strip("()").split(","))
                running.append(
                    (
                        info,
                        pool.apply_async(
                            run_one,
                            (
                                fid,
                                iid,
                                self.budget,
                                plain(info.config),
                                int(info.seed or 0),
                                self.trial_limit,
                            ),
                        ),
                        time.time(),
                    )
                )
                asked += 1
                self.started(k, record, 1)
            if not running:
                break
            done = [x for x in running if x[1].ready()]
            if not done:
                if time.time() - begun > self.program_limit:
                    raise TimeoutError(
                        f"the tuning of the hyper-parameters took longer than {self.program_limit} seconds"
                    )
                if time.time() - min(x[2] for x in running) > 3 * self.trial_limit + 60:  # a worker that died
                    raise TimeoutError("a trial did not come back")
                time.sleep(0.005)
                continue
            for x in done:
                running.remove(x)
                auc, note, cpu = x[1].get()
                record["cpu_of_trials"] += cpu
                record["late"] += note == "late"
                record["trial errors"] += note not in (None, "late")
                t, c = time.time(), time.process_time()
                smac.tell(x[0], TrialValue(cost=1 - auc), save=False)
                inside += time.time() - t
                record["cpu_of_smac"] += time.process_time() - c
                told += 1
                record["trials"] = told
        record.update(
            trials=told, seconds_tuning=round(time.time() - begun, 1), seconds_in_smac=round(inside, 1)
        )
        best = smac.intensifier.get_incumbent()
        return {} if best is None else plain(best)

    def started(self, k, record, n):
        """Counts runs as they are started, on disk too: a run of LLaMEA that is stopped loses the record
        of its program, not its count."""
        record["runs"] += n
        with open(os.path.join(self.out, "programs", f"p{k:03d}.runs"), "w") as f:
            f.write(str(record["runs"]))

    def __call__(self, solution, explogger=None):
        start = time.time()
        k = len(glob.glob(os.path.join(self.out, "programs", "*.try")))
        os.makedirs(os.path.join(self.out, "programs"), exist_ok=True)
        open(os.path.join(self.out, "programs", f"p{k:03d}.try"), "w").write(solution.code)
        read, why = solution.metadata.get(
            "space_reading", ("theirs" if solution.configspace is not None else "none", None)
        )
        record = {
            "t": start,
            "program": k,
            "name": solution.name,
            "space": read,
            "why no space": why,
            "lists read as ranges": solution.metadata.get("lists_as_ranges", 0),
            "space used up": False,
            "fell back": False,
            "trials": 0,
            "late": 0,
            "trial errors": 0,
            "runs": 0,
            "cpu_of_trials": 0.0,
            "cpu_of_smac": 0.0,
            "processors": len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count(),
        }
        cpu0 = whole_cpu()

        def fall_back(e):
            """Difference 15: only for a space from our extra readings, and only for an error that can be the
            program's; any other error goes on. Called inside an except block."""
            if read not in ("second", "third") or isinstance(e, B.EvaluatorDown):
                raise
            record.update(
                {
                    "fell back": True,
                    "error with the space": repr(e)[:500],
                    "error of with the space": whose(e),
                }
            )

        def final(params):
            code = fixed(solution.code, solution.name, params)
            self.started(k, record, 216)
            aucs, seconds = B.evaluate_code(
                code,
                "Assembled",
                budget=self.budget,
                dim=DIM,
                workers=self.workers,
                timeout=self.program_limit,
            )
            record["final_worker_seconds"] = round(seconds * self.workers, 1)
            return params, code, aucs

        try:
            ctx = mp.get_context("forkserver")
            B._load_isolated(solution.code, solution.name, ("numpy",), ctx)
            with ctx.Pool(self.workers, initializer=B._load, initargs=(solution.code, solution.name)) as pool:
                try:
                    pool.apply_async(B._alive).get(timeout=B.POOL_START_SECONDS)
                except mp.TimeoutError:
                    raise B.EvaluatorDown("the workers did not start") from None
                try:
                    self.started(k, record, 1)
                    # the worker imports this file first
                    pool.apply_async(first_run).get(timeout=B.POOL_START_SECONDS + self.trial_limit)
                except mp.TimeoutError:
                    raise TimeoutError("the first run did not end") from None
                except Exception as e:
                    if (line := getattr(e, "candidate_line", None)) is None:
                        raise
                    B._raise_at(e, line or B._class_line(solution.code, solution.name))
                try:
                    params = {} if solution.configspace is None else self.tune(solution, pool, k, record)
                except Exception as e:
                    fall_back(e)
                    params = {}
            try:
                params, code, aucs = final(params)
            except Exception as e:
                if record["fell back"]:  # these were the defaults already
                    raise
                fall_back(e)
                params, code, aucs = final({})
        except BaseException as e:
            append(
                os.path.join(self.out, "evals.jsonl"),
                record
                | {
                    "cpu_whole": whole_cpu() - cpu0,
                    "seconds": time.time() - start,
                    "error": repr(e)[:500],
                    "error of": whose(e),
                },
            )
            raise
        mean = float(np.mean(aucs))
        with open(os.path.join(self.out, "programs", f"p{k:03d}.py"), "w") as f:
            f.write(code)
        saved = os.path.join(self.out, "best.json")
        if not os.path.exists(saved) or mean >= json.load(open(saved))["aocc"]:
            open(os.path.join(self.out, "best.py"), "w").write(code)
            json.dump(
                {"program": k, "name": solution.name, "class": "Assembled", "params": params, "aocc": mean},
                open(saved, "w"),
            )
        append(
            os.path.join(self.out, "evals.jsonl"),
            record
            | {
                "cpu_whole": whole_cpu() - cpu0,
                "seconds": time.time() - start,
                "aocc": mean,
                "std": float(np.std(aucs)),
                "params": params,
            },
        )
        solution.add_metadata("aucs", aucs.tolist())
        solution.add_metadata("incumbent", params)
        solution.add_metadata("program", k)
        solution.set_scores(
            mean,
            f"The algorithm {solution.name} got an average Area over the convergence curve (AOCC, 1.0 is the best) score of {mean:0.2f} with optimal hyperparameters {params}."
            + (f" with error: {MISSING}" if read == "none" or record["fell back"] else ""),
        )
        return solution


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--budget", type=int, default=100, help="programs, one model call each")
    ap.add_argument("--trials", type=int, default=2000, help="runs of SMAC for one program")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--trial-limit", type=float, default=60)
    ap.add_argument("--program-limit", type=float, default=14400)
    ap.add_argument("--model", default="qwen3-coder-next")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue the run of this folder with LLaMEA's own warm start, if it has one",
    )
    a = ap.parse_args()

    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    os.chdir(a.out)
    for f in ("evals.jsonl", "answers.jsonl"):  # both are read when the run goes on and when it ends
        open(f, "a").close()
    np.random.seed(a.run)
    random.seed(a.run)
    budget = 10000  # evaluations a run, as in the LLaMEA paper
    if a.resume and (saved := sorted(glob.glob("exp*/llamea_config.pkl"))):
        assert len(saved) == 1, saved
        es = Told.warm_start(os.path.dirname(saved[0]))
        assert (
            es is not None
            and es.budget == a.budget
            and es.llm.model == a.model
            and es.f.trials == a.trials
            and es.f.budget == budget
        ), "the saved run is another one"
        es.llm._client_kwargs["base_url"] = f"http://{a.host}:{a.port}/v1"
        es.llm.client = openai.OpenAI(**es.llm._client_kwargs)
        es.f.workers = a.workers
        print("resumed at", len(es.run_history), "programs", flush=True)
        records, answers = (
            sum(1 for _ in open(os.path.join(a.out, f))) for f in ("evals.jsonl", "answers.jsonl")
        )
        append(
            os.path.join(a.out, "resumes.jsonl"), {"t": time.time(), "records": records, "answers": answers}
        )
        return finish(a, es.run())
    llm = SavedLLM(
        "local",
        a.model,
        base_url=f"http://{a.host}:{a.port}/v1",
        log_path=os.path.join(a.out, "llm_calls.jsonl"),
        seed_base=1_000_000 * (a.run + 1),
        answers=os.path.join(a.out, "answers.jsonl"),
    )
    es = Told(
        Evaluator(a.out, a, budget),
        llm=llm,
        role_prompt=ROLE_PROMPT,
        task_prompt=TASK_PROMPT,
        example_prompt=EXAMPLE_PROMPT,
        output_format_prompt=FORMAT_PROMPT,
        operators=FEEDBACK_PROMPTS,
        experiment_name=f"hpo-run{a.run}",
        budget=a.budget,
        n_parents=1,
        n_offspring=1,
        elitism=True,
        HPO=True,
        eval_timeout=4 * int(a.program_limit),
        max_workers=1,
        parallel_backend="threading",
    )
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(
            vars(a)
            | {
                "eval_budget": budget,
                "dimensions": [DIM],
                "t": time.time(),
                "llamea": {
                    k: getattr(es, k)
                    for k in ("n_parents", "n_offspring", "elitism", "HPO", "budget", "eval_timeout")
                },
            },
            f,
            indent=1,
        )
    finish(a, es.run())


def finish(a, best):
    records = [json.loads(line) for line in open(os.path.join(a.out, "evals.jsonl"))]
    seen = {r["program"] for r in records}
    lost = sum(
        int(open(p).read() or 0)
        for p in glob.glob(os.path.join(a.out, "programs", "*.runs"))
        if int(os.path.basename(p)[1:-5]) not in seen
    )
    total = {
        k: round(sum(r.get(k, 0) for r in records), 1)
        for k in (
            "runs",
            "late",
            "cpu_of_trials",
            "cpu_of_smac",
            "cpu_whole",
            "final_worker_seconds",
            "seconds",
        )
    }
    hours = total["cpu_whole"] / 3600
    append(
        os.path.join(a.out, "done.jsonl"),
        total
        | {
            "t": time.time(),
            "best_name": getattr(best, "name", None),
            "best_aocc": getattr(best, "fitness", None),
            "calls": sum(1 for _ in open(os.path.join(a.out, "llm_calls.jsonl"))),
            "programs": len(records),
            "runs": int(total["runs"]) + lost,
            "runs_of_programs_cut_by_a_stop": lost,
            "processor_hours": round(hours, 3),
            "minutes": round(total["seconds"] / 60, 1),
        },
    )


if __name__ == "__main__":
    main()
