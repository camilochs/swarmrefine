# SwarmRefine: instructions for an agent

SwarmRefine designs an optimization algorithm. A language model writes candidate algorithms, always from the same request, and a swarm of processes repairs, tests and refines them without calling the model again. The result is one Python file.

## Install

Python 3.12, Linux or macOS. Run every command from the root of the repository.

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Run

Without a model, on recorded answers (a few minutes, 4 cores):

```
python -m swarmrefine.swarm --folder runs/trial --agents 4 --minutes 4 --calls 10 --recording recordings/526.json.gz --recording-scale 0.2
```

With a model behind an OpenAI-compatible server:

```
python -m swarmrefine.swarm --folder runs/one --agents 8 --minutes 39 --calls 100 --url http://127.0.0.1:8000 --model NAME
```

- `--folder`: a new folder. A folder that holds a run is refused.
- `--agents`: 3 or more, and no more than the cores of the machine. Each agent is one process with one thread.
- `--minutes`: the time of the search. The final comparison comes after it and is not included.
- `--calls`: the calls to the model. They are spread over half of the time left.
- `--url`: the address without `/v1`; the program adds `/v1/chat/completions`. A key goes in the environment variable `SWARMREFINE_API_KEY`.
- `--request '{"temperature": 0.6}'`: more fields for the request, as JSON.
- `--dim`: the dimension of the functions, 5 if it is not given.

A run takes `--minutes` plus the final comparison, so start it in the background and wait for the process to end. It prints one line a minute, and at the end the path of the final algorithm. The last line of `runs/one/progress.jsonl` has the same facts as JSON.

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

The exit code is 0 if there is a `final_algorithm.py`. If it is 1, no algorithm of the model ran: read the events `algorithm failed` and `call failed` in `agent-*.jsonl`.

```
python -m swarmrefine.check runs/one                                                                       # PASS and exit code 0, or the broken rules and 1
python -m swarmrefine.score runs/one/final_algorithm.py --instances 60326-60350 --seeds 421-423            # the score, on instances that the search does not use
```

Report the score of `swarmrefine.score`. The estimates in `progress.jsonl` come from the search itself. Take instances between 60000 and 299999, which the search does not use.

## Another task

The task enters in four places, and nothing else knows the benchmark:

1. `TASK` in `swarmrefine/swarm.py`: the description that the model reads.
2. `measure(code, i, limit)` in `swarmrefine/evaluator.py`: it runs a program on instance `i` and returns a numpy array of scores, higher is better and 0 or more, or a text with the error. The array may have any length, and its mean is the score of the test. A new `i` must give a new instance.
3. `FRAME` in `swarmrefine/swarm.py`: what a program finds in its memory `s` (the function, the bounds, the budget).
4. `RUNTIME` in `swarmrefine/evaluator.py`: the same for the file that is delivered.

`swarmrefine/score.py` and `swarmrefine/aocc.py` are for the BBOB functions. If your score is a cost, turn it into a value that grows when the program is better and is never negative, because a test that fails counts as 0.

## The paper's numbers

`python results/tables.py` computes them from `results/scores.csv`, which has the 24 scores of each program (three seconds). `python results/program.py systems SwarmRefine 520 72 > a.py` writes one of those programs, and `swarmrefine.score` scores it again on the instances and seeds of its row.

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

`python -m pytest tests` (install `pytest`; about ten minutes with 4 cores, and `.github/workflows/test.yml` runs it in three parts side by side) runs the swarm twice, checks its record, breaks that record on purpose to see that the checker notices, and measures recorded algorithms again. Run it before you deliver a change. The names of the pieces in the code are those of the paper: Write, Repair, Choose, Change, Join, Compare.
