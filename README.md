# SwarmRefine

A language model proposes optimization algorithms, and a swarm of small processes, one on each core, refines them. The model is called for one thing only, to write a new algorithm. The swarm repairs it, tests it and searches the values of its parameters without another call.

If you have asked a language model for an optimization algorithm, you know the loop. The code reads an attribute that nobody set, so you paste the error and ask again. Then it runs, and its constants are 0.5, 0.9 and 50, and nothing tells you whether those values are good for your problem. You ask for something better, three things change at once, and you cannot tell which one helped. Every turn costs a call. I wanted to pay for the algorithm once and leave the rest to the cores of the machine.

## Try it without a model

The repository has the answers that the models gave in my experiments, so the swarm can work on them without a model. With Python 3.12 and four cores, this takes about six minutes from the root of the repository:

```
pip install -r requirements.txt
python -m swarmrefine.swarm --folder runs/trial --agents 4 --minutes 4 --calls 10 --recording recordings/526.json.gz --recording-scale 0.2
```

```
minute 0.2: 1 of 10 answers tested, 1 algorithms run, 1 tests, highest estimated score 0.0942
minute 2.2: 10 of 10 answers tested, 4 algorithms run, 12 tests, highest estimated score 0.5406
minute 3.0: 10 of 10 answers tested, 4 algorithms run, 22 tests, highest estimated score 0.5406
minute 4.0: 10 of 10 answers tested, 4 algorithms run, 22 tests, highest estimated score 0.5406
final comparison of 5 configurations
runs/trial/final_algorithm.py
```

Four of the ten recorded answers hold an algorithm that runs. The others are discarded and the run goes on. When the last answer has been tested, the agents join on one algorithm, and at the end the final comparison selects the result. A score goes from 0 to 1, and it is higher when the algorithm gets closer to the optimum with fewer evaluations. The one printed each minute is an estimate from the few tests made so far.

The result is one file that needs only numpy. It minimizes a function over [-5, 5] in every coordinate, returns the lowest value and leaves its point in `x`. Here it runs, from inside `runs/trial`, on Rosenbrock's function, whose minimum is 0 at (1, 1, 1, 1, 1):

```python
from final_algorithm import Assembled

def rosenbrock(x):
    return float(sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

algorithm = Assembled(budget=10000, dim=5)
print(algorithm(rosenbrock), algorithm.x)
```

```
7.3303983115259e-11 [0.99999943 0.99999861 0.99999728 0.99999513 0.99999017]
```

Two more commands look at a run from outside. The first reads its record and takes every decision again by the rules of the method. The second scores the algorithm on instances that the search did not use:

```
python -m swarmrefine.check runs/trial
```

```
     8  changes, apart
     1  accepted, apart
     4  agents that joined
    10  calls
     0  algorithms repaired
     5  configurations in the final comparison
     0  errors of an agent
PASS
```

```
python -m swarmrefine.score runs/trial/final_algorithm.py --instances 60326-60328 --seeds 421
```

```
runs/trial/final_algorithm.py  mean 0.4451
  f1 0.8774  f2 0.6589  f3 0.1091  f4 0.1183  f5 0.9926  f6 0.6994  f7 0.8687  f8 0.7004  f9 0.5101  f10 0.6744  f11 0.7031  f12 0.4506  f13 0.4425  f14 0.8115  f15 0.1080  f16 0.2079  f17 0.3857  f18 0.2639  f19 0.3207  f20 0.2082  f21 0.1662  f22 0.1419  f23 0.1910  f24 0.0729
```

## Use it with your model

The program calls a server with the OpenAI interface. I used Qwen3-Coder-Next, an open-weight model, served with vLLM on one node with four GPUs and 80 cores:

```
vllm serve Qwen/Qwen3-Coder-Next --served-model-name qwen3-coder-next --tensor-parallel-size 4 --enable-expert-parallel --max-model-len 32768 --max-num-seqs 48 --port 8000
python -m swarmrefine.swarm --folder runs/one --agents 72 --minutes 39 --calls 100 --url http://127.0.0.1:8000 --model qwen3-coder-next
```

Use as many agents as free cores, and at least 3, because a move of the last phase combines up to three configurations and each one can then come from a different agent. If the server asks for a key, put it in the variable `SWARMREFINE_API_KEY`.

The swarm runs code that a model wrote. That code is read before it runs and can only import a short list of modules, but it is not locked in. Run it in a container, or on a machine where nothing can be lost.

## Give it to an agent

[`AGENTS.md`](AGENTS.md) is written for a coding agent. It says how to install, run and check, what each file of a run means, and which four places change for another task. You can start with something like this:

> Read AGENTS.md. Do the trial, tell me the score of the final algorithm, and then run it with the model at http://127.0.0.1:8000 for 39 minutes.

## How it works

The method has five principles, and the pieces that carry them out are in [`swarmrefine/swarm.py`](swarmrefine/swarm.py):

1. **The model proposes, the swarm refines.** The request to the model is always the same: a new algorithm, written as 4 to 8 functions that share a memory (*Write*). From the values that the model wrote, the agents search better ones (*Change*).
2. **Any answer may fail.** An algorithm that does not run is repaired without the model, by taking out a statement or giving a missing value (*Repair*). If it still fails, the swarm goes on with the others.
3. **Tests guide the effort.** An agent starts more often from the configurations whose scores promise more (*Choose*).
4. **First apart, then together.** Each agent follows its own line until the last answer has been tested. Then all of them work on one selected algorithm and combine what each one found (*Join*).
5. **The search does not judge its own result.** The final algorithm is selected on instances that no agent used (*Compare*).

## The numbers

On the 24 functions of the BBOB benchmark, in 5 dimensions, with the same model and 100 calls for each system, the final algorithms of SwarmRefine score 22 % higher than those of LLaMEA and 17 % higher than those of LLaMEA-HPO. With only 3 agents, in about the processor hours of LLaMEA, they still score 12 % higher than LLaMEA's. The scores of every program on every function are in `results/scores.csv`, and one command computes the numbers of the paper from them:

```
python results/tables.py
```

It starts like this:

```
Table 3. Final score in 5 dimensions, half of its interval, and lowest run
  SwarmRefine, 72 agents                         0.5466  ±0.0113  0.5172  20 runs
  SwarmRefine, 5 agents                          0.5124  ±0.0173  0.4355  20 runs
  SwarmRefine, 3 agents                          0.5031  ±0.0173  0.4404  20 runs
  LLaMEA-HPO                                     0.4682  ±0.0293  0.3899  10 runs
  LLaMEA                                         0.4491  ±0.0218  0.3646  20 runs
  Model alone                                    0.4675  ±0.0174  0.4056  20 runs
  Tuned CMA-ES                                   0.6483
Differences, with the p of Holm's correction over the six
  72 agents - LLaMEA                             +0.0975  [+0.0735, +0.1215]  p < 0.00001
  72 agents - LLaMEA, our restart and bounds     +0.0927  [+0.0664, +0.1190]  p < 0.00001
  72 agents - LLaMEA-HPO                         +0.0783  [+0.0478, +0.1089]  p = 0.00023
  72 agents - Model alone                        +0.0791  [+0.0646, +0.0937]  p < 0.00001  20/20
  5 agents - LLaMEA                              +0.0633  [+0.0363, +0.0903]  p = 0.00009
  3 agents - LLaMEA                              +0.0540  [+0.0271, +0.0810]  p = 0.00025
```

In the second difference, LLaMEA's algorithms also start again when they end early and stay inside the bounds, as those of SwarmRefine do.

The programs are here too. This takes the final algorithm of one of the runs and scores it on three instances:

```
python results/program.py systems SwarmRefine 520 72 > a.py
python -m swarmrefine.score a.py --instances 60326-60328 --seeds 421
```

```
{'experiment': 'systems', 'system': 'SwarmRefine', 'agents': '72', 'calls': '100', 'run': '520', 'dim': '5', 'instances': '60326-60350', 'seeds': '421-423', 'program': '9d849c6176b15d97'}
a.py  mean 0.5863
  f1 0.9240  f2 0.8388  f3 0.1565  f4 0.1439  f5 0.9749  f6 0.8170  f7 0.9267  f8 0.8050  f9 0.8102  f10 0.7475  f11 0.8197  f12 0.6363  f13 0.7405  f14 0.8975  f15 0.1344  f16 0.2463  f17 0.6877  f18 0.5020  f19 0.2149  f20 0.7221  f21 0.6528  f22 0.3929  f23 0.1866  f24 0.0927
```

## What is in each folder

| Folder | What it has |
|---|---|
| `swarmrefine/` | the system (`swarm.py`), the test of an algorithm (`evaluator.py`), the checker of a run (`check.py`) and the final score (`score.py`) |
| `recordings/` | the answers of the models in the experiments, with the minute at which each one came |
| `results/` | the scores, the 799 programs behind them and the script of the tables |
| `baselines/` | LLaMEA, LLaMEA-HPO and the tuned CMA-ES as I ran them, with their own `requirements-baselines.txt` |
| `tests/` | `python -m pytest tests`, about ten minutes with four cores |

The code is under the MIT license. The files of `baselines/` build on [LLaMEA](https://github.com/XAI-liacs/LLaMEA), whose license is in `LICENSE-LLaMEA`.
