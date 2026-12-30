# SwarmRefine: instructions for an agent

SwarmRefine designs an optimization algorithm for the 24 functions of the BBOB benchmark; another problem needs changes in the code (see Another task). A language model writes candidate algorithms, always from the same request, and a swarm of processes repairs, tests and refines them without calling the model again. The result is one Python file.

## Install

Python 3.12, Linux or macOS. Run every command from the root of the repository.

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Run

Without a model, on recorded answers (about nine minutes, 4 cores):

```
python -m swarmrefine.swarm --folder runs/trial --agents 4 --minutes 6 --calls 10 --recording recordings/526.json.gz --recording-scale 0.8
```

With a model behind an OpenAI-compatible server:

```
python -m swarmrefine.swarm --folder runs/one --agents 8 --minutes 39 --calls 100 --url http://127.0.0.1:8000 --model NAME
```

- `--folder`: a new folder. A folder that holds a run is refused.
- `--agents`: 3 or more, and no more than the cores of the machine. Each agent is one process with one thread.
- `--minutes`: the time of the search. The final comparison comes after it and is not included.
- `--calls`: the calls to the model. They are spread over half of the time left.
- `--url`: the address of the server; the program adds `/v1/chat/completions`. A key goes in the environment variable `SWARMREFINE_API_KEY`.
- `--request '{"temperature": 0.6}'`: more fields for the request, as JSON. A field with `null` is not sent: a server that refuses `max_tokens` takes `'{"max_tokens": null, "max_completion_tokens": 16384}'`.
- `--dim`: the dimension of the functions, 5 if it is not given.

A run takes `--minutes` plus the final comparison, which took from 2 to 7 minutes with 72 agents and up to about 40 with 3 in the paper's runs, so start it in the background and wait for the process to end. It prints one line a minute once an algorithm has run, and at the end the path of the final algorithm. The last line of `runs/one/progress.jsonl` has the same facts as JSON. Nothing is written during the two comparisons: the one that selects the algorithm to refine together, when the last answer has been tested, and the final one.

The first time that a call to the model fails, one line says so on the standard error, with the address and the reason. Failed calls are repeated until the time ends; `grep "call failed" runs/one/agent-*.jsonl` lists them. To stop a run, send SIGTERM (or Ctrl-C) to the command: its agents and the programs that they run end with it.

The programs that the model writes are executed on this machine. They are read before they run and may import only the modules listed in `MODULES` of `swarmrefine/evaluator.py`. That check is not a sandbox: use a container or an account with nothing to lose.

## Result

| File in the folder of the run | What it is |
|---|---|
| `final_algorithm.py` | the result: class `Assembled(budget, dim)`, called with the function to minimize over [-5, 5] in every coordinate; it returns the lowest value and leaves its point in `.x`; it needs only numpy |
| `final.json` | the configurations of the final comparison, their tests and which one was selected |
| `best_algorithm.py` | the one with the highest estimate so far; at the end, what the run would return without Compare |
| `progress.jsonl` | one line every few seconds |
| `agent-NNNN.jsonl` | what each agent did, with the text of every call |
| `ledger/`, `board/`, `common/` | the record that the checker reads |

The exit code is 0 if there is a `final_algorithm.py`. If it is 1, read the last line on the screen. It says which option is wrong, that the folder holds another run, that the run was stopped, or that no algorithm of the model runs; in the last case, look for the events `algorithm failed` and `call failed` in `agent-*.jsonl`.

```
python -m swarmrefine.check runs/one                                                                       # PASS and exit code 0, or the broken rules and 1
python -m swarmrefine.score runs/one/final_algorithm.py --instances 60326-60350 --seeds 421-423            # the score, on instances that the search does not use
```

Report the score of `swarmrefine.score`, and give it `--dim` if the run had it. The estimates in `progress.jsonl` come from the search itself. Take instances between 60000 and 299999, which the search does not use. Inside a run, both comparisons take the instances from 600 on, and no agent tests on them.

## Another task

Choose, Change, Join and Compare only know programs, numbers of instances and arrays of scores. The rest is for BBOB, and it is in these places:

| File | Place | What to put there |
|---|---|---|
| `swarmrefine/swarm.py` | `TASK`, `REQUEST` | the text that the model reads: the problem, what a component finds in `s`, and the score |
| `swarmrefine/swarm.py` | `FRAME` | what `s` holds, and how a program that ends early starts again |
| `swarmrefine/swarm.py` | `MISSING_VALUES` | what Repair gives to an attribute that nobody set; `s.lb` and `s.ub` are among them |
| `swarmrefine/evaluator.py` | `RUNTIME` | in `_make_func`, the object through which a program sees an instance; in `Assembled`, how the delivered file is called |
| `swarmrefine/evaluator.py` | `one`, `block`, `EVALUATIONS`, `RUN_SECONDS`, `TEST_SECONDS` | one run and its score, the runs of a test, and their limits: 10,000 evaluations and 20 seconds a run, 120 seconds a test |
| `swarmrefine/evaluator.py` | `per_instance` | `reshape(24, len(iids))`: 24 is the number of scores of a test on one instance |

What the other pieces expect:

- **Keep `measure`, `run_tasks` and `check_method`.** They read a program before it runs, run it in a process of its own and kill it when its time ends.
- **Keep the names `Memory`, `Algorithm`, `build` and `{parts}` in `FRAME`, and the ending ` (line N)` of the errors in `one`.** Repair finds the statement that failed by them.
- **Scores**: higher is better, never negative, and between 0 and about 1. A test that fails counts as 0, and a score is stored with 5 or 6 decimals. Turn a cost into the cost of a reference solution divided by the cost found.
- **Instances**: a number always means the same instance, and another number, another instance. The swarm asks for 200, for 600 to 999, for 1000 and above, and for 300000 and above, so a fixed set of a few instances is not enough. Generate them from the number, and keep the known benchmark for the final score.

Before a run, measure one program written by hand, a class `Algorithm(budget, dim)` with a method `__call__(func)`. The result has to be an array of scores, and a text means an error. The dimension is 5, or the one in the variable `SWARMREFINE_DIM`:

```
python -c "from swarmrefine.evaluator import measure; print(measure(open('a.py').read(), 1000, 120))"
```

Then make a short run, with 3 agents, 6 calls and 5 minutes, and check it with `swarmrefine.check`. The recordings, `tests/`, `swarmrefine/score.py`, `swarmrefine/aocc.py` and `baselines/` are for BBOB and do not serve for another task.

## The paper's numbers

`python results/tables.py` computes them from `results/scores.csv`, which has the 24 scores of each program, and `results/scores-combined.csv`, which has the scores of the final algorithms on 100 combinations of the functions (three seconds). `results/mixed.py` makes the second file's scores again, and needs `modcma==2.0.0` for the tuned CMA-ES. `python results/program.py systems SwarmRefine 520 72 > a.py` writes one of those programs, and `swarmrefine.score` scores it again on the instances and seeds of its row.

Every run used `--minutes 39 --calls 100` and 10,000 evaluations for each run of an algorithm. A recording is the file `recordings/N.json.gz`, where N is the column `run` of the scores, with the answers of the model and the minute at which each one came. What changes:

| Rows of `results/scores.csv` | Options |
|---|---|
| systems, SwarmRefine with 72 agents, runs 520-539 | `--agents 72`, `--seed` 580 to 599, with the model; recordings 520 to 539 are the answers that these runs got |
| systems, SwarmRefine with 5 and with 3 agents | `--agents 5` and `--agents 3`, recordings 520-539 |
| systems, Model alone | `--agents 72 --without change,repair --minutes 10 --recording-scale 0.25641`, recordings 520-539 |
| pieces | `--agents 72`, recordings 500-519, whole and with `--without` and one of `repair`, `choose`, `change`, `join`; `--without pooling` is Join with the record of one agent |
| pieces, SwarmRefine without Compare | `best_algorithm.py` of the whole runs, once they have ended |
| agents | `--agents` 3, 5, 9, 18, 36 and 72, recordings 500-519, whole and with `--without join` |
| calls | not runs of their own, and there is no command for them: what each system would return after 10, 25, 50, 75 and 100 calls of the runs above; for SwarmRefine, the final comparison among what the agents had, apart, when that answer had been received |
| call schedule | `--agents 72`, recordings 520-539, whole and with `--recording-share 0` |
| dimensions, refined in 20 D | `--agents 72 --dim 20`, recordings `520-20d` to `539-20d`: the same answers, with their first tests in 20 dimensions |
| algorithms of LLaMEA | `--agents 72`, `--seed` 1240 to 1259, recordings 540-559: the algorithms that LLaMEA wrote in its 20 runs |
| models | `--agents 72`, recordings 140-145 (Qwen3-Coder-Next) and 340-345 (Kimi K2.5) |

A run is not repeated bit by bit: the agents share one clock and one machine, so the order of their steps changes from one run to the next. The scores of a finished program are repeated exactly.

LLaMEA, LLaMEA-HPO and the tuned CMA-ES are in `baselines/`, with an environment of their own (`requirements-baselines.txt`). The first lines of each file have its command and its differences from the authors' code.

## Changing the code

`python -m pytest tests` (install `pytest`; about fifteen minutes with 4 cores, and `.github/workflows/test.yml` runs it in three parts side by side) runs the swarm twice, checks its record, breaks that record on purpose to see that the checker notices, and measures recorded algorithms again. Run it before you deliver a change. The names of the pieces in the code are those of the paper: Write, Repair, Choose, Change, Join, Compare.
