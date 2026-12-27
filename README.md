<p align="center">
  <img src="images/swarmrefine.svg" width="100%" alt="SwarmRefine: the language model proposes, the swarm refines. An animation of a recorded run.">
</p>

<p align="center">
  <a href="#try-it-without-a-model"><b>Try it</b></a> &nbsp;·&nbsp;
  <a href="#use-it-with-your-model"><b>Use your model</b></a> &nbsp;·&nbsp;
  <a href="#give-it-to-an-agent"><b>Give it to an agent</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#the-numbers"><b>Numbers</b></a>
</p>

A language model writes optimization algorithms, and a swarm of agents, small processes with one processor core each, refines them. The model is called for one thing only, to write a new algorithm. The swarm repairs it, tests it and searches the values of its parameters without another call. This is the code of the paper *The Language Model Proposes, the Swarm Refines: Automated Design of Optimization Algorithms*. It designs algorithms for continuous black-box optimization, tested on the 24 functions of the BBOB benchmark, and [`AGENTS.md`](AGENTS.md) says what to change for another problem.

<sub>In the animation, a recorded run with 72 agents. Each sphere is an algorithm that the model wrote, higher and darker when its score is higher. Each dot is an agent.</sub>

<p align="center">
  <img src="images/numbers.svg" width="100%" alt="22 % higher mean score than LLaMEA and 17 % higher than LLaMEA-HPO, with the same model and 100 calls each. 12 % higher than LLaMEA with only 3 agents. 20 of 20 runs of LLaMEA end higher when the swarm refines what they wrote. No call to the model to refine an algorithm.">
</p>

## What 100 calls buy

If you have asked a language model for an optimization algorithm, you know the loop. The code reads an attribute that nobody set, so you paste the error and ask again. Then it runs, and its constants are 0.5, 0.9 and 50, and nothing tells you whether those values are good for your problem. You ask for something better, three things change at once, and you cannot tell which one helped. Every turn costs a call. I wanted to pay for the algorithm once and leave the rest to the cores of the machine.

<p align="center">
  <img src="images/calls.svg" width="100%" alt="With 100 calls, LLaMEA has a first algorithm and 99 changes of the best so far, each written by the model. SwarmRefine has 100 algorithms, and the agents search their parameters without another call.">
</p>

## Try it without a model

The repository has the answers that the models gave in my experiments, so the swarm can work on them without a model. With Python 3.12 and four cores, this takes about nine minutes from the root of the repository:

```bash
pip install -r requirements.txt
python -m swarmrefine.swarm --folder runs/trial --agents 4 --minutes 6 --calls 10 --recording recordings/526.json.gz --recording-scale 0.8
```

```
minute 0.4: 1 of 10 answers tested, 1 algorithms run, 1 tests, highest estimated score 0.0942
minute 1.0: 4 of 10 answers tested, 3 algorithms run, 11 tests, highest estimated score 0.5406
minute 2.0: 4 of 10 answers tested, 3 algorithms run, 15 tests, highest estimated score 0.4706
minute 4.0: 10 of 10 answers tested, 4 algorithms run, 17 tests, highest estimated score 0.4706
minute 5.0: 10 of 10 answers tested, 4 algorithms run, 24 tests, highest estimated score 0.5406
minute 6.0: 10 of 10 answers tested, 4 algorithms run, 24 tests, highest estimated score 0.5406
final comparison of 5 configurations
runs/trial/final_algorithm.py
```

Four of the ten recorded answers hold an algorithm that runs. The others are discarded and the run goes on. When the last answer has been tested, the agents join on one algorithm, and at the end the final comparison selects the result. A score is a mean over the 24 functions, from 0 to 1, and it is higher when the algorithm gets closer to the optimum with fewer evaluations. The one printed each minute is an estimate from the few tests made so far. Your outputs will differ a little, because what the agents do depends on the speed of your cores.

The result is one file that needs only numpy. It minimizes a function over [-5, 5] in every coordinate, returns the lowest value and leaves its point in `x`. Here it runs, from inside `runs/trial`, on Rosenbrock's function, whose minimum is 0 at (1, 1, 1, 1, 1):

```python
from final_algorithm import Assembled

def rosenbrock(x):
    return float(sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

algorithm = Assembled(budget=10000, dim=5)
print(algorithm(rosenbrock), algorithm.x)
```

```
5.710879108551665e-11 [0.99999955 0.99999944 0.99999839 0.99999656 0.999993  ]
```

Two more commands look at a run from outside. The first reads its record and takes every decision again by the rules of the method; *apart* is the time before the agents join, and the calls are here the recorded answers. The second scores the algorithm on instances that the search did not use:

```bash
python -m swarmrefine.check runs/trial
```

```
     9  changes, apart
     1  accepted, apart
     4  agents that joined
    10  calls
     0  algorithms repaired
     5  configurations in the final comparison
     0  errors of an agent
PASS
```

```bash
python -m swarmrefine.score runs/trial/final_algorithm.py --instances 60326-60328 --seeds 421
```

```
runs/trial/final_algorithm.py  mean 0.4387
  f1 0.9101  f2 0.7478  f3 0.1225  f4 0.1001  f5 0.9926  f6 0.7710  f7 0.1834  f8 0.3572  f9 0.7679  f10 0.7406  f11 0.7786  f12 0.5157  f13 0.4974  f14 0.8647  f15 0.1022  f16 0.2261  f17 0.3828  f18 0.2444  f19 0.2021  f20 0.1846  f21 0.4229  f22 0.1421  f23 0.1836  f24 0.0884
```

## Use it with your model

The program calls a server with the OpenAI interface. I used Qwen3-Coder-Next, an open-weight model, served with vLLM on one node with four GPUs and 80 cores:

```bash
vllm serve Qwen/Qwen3-Coder-Next --served-model-name qwen3-coder-next --tensor-parallel-size 4 --enable-expert-parallel --max-model-len 32768 --max-num-seqs 48 --port 8000
python -m swarmrefine.swarm --folder runs/one --agents 72 --minutes 39 --calls 100 --url http://127.0.0.1:8000 --model qwen3-coder-next
```

Use as many agents as free cores, and at least 3: once they work together, a new configuration can combine three others, and each one can then come from a different agent. If the server asks for a key, put it in the variable `SWARMREFINE_API_KEY`.

The swarm runs code that a model wrote. That code is read before it runs and can only import a short list of modules, but it is not locked in. Run it in a container, or on a machine where nothing can be lost.

## Give it to an agent

[`AGENTS.md`](AGENTS.md) is written for a coding agent. It says how to install, run, check and stop, what each file of a run means, and what changes for another task. You can start with something like this:

> Read AGENTS.md. Do the trial, tell me the score of the final algorithm, and then run it with the model qwen3-coder-next at `http://127.0.0.1:8000`, with 100 calls, 39 minutes and one agent for each free core.

## How it works

The method has five principles, and the pieces that carry them out are in [`swarmrefine/swarm.py`](swarmrefine/swarm.py):

<table>
  <tr>
    <td width="156"><img src="images/principle-1.svg" width="130" alt=""></td>
    <td><b>1. The model proposes, the swarm refines.</b><br>The request to the model is always the same: a new algorithm, written as 4 to 8 functions that share a memory (<i>Write</i>). From the values that the model wrote for its parameters, the agents search better ones, one change at a time (<i>Change</i>). An algorithm with its values is a configuration.</td>
  </tr>
  <tr>
    <td width="156"><img src="images/principle-2.svg" width="130" alt=""></td>
    <td><b>2. Any answer may fail.</b><br>An algorithm that does not run is repaired without the model, by taking out a statement or giving a missing value (<i>Repair</i>). If it still fails, the swarm goes on with the others.</td>
  </tr>
  <tr>
    <td width="156"><img src="images/principle-3.svg" width="130" alt=""></td>
    <td><b>3. Tests guide the effort.</b><br>An agent starts more often from the configurations whose scores promise more (<i>Choose</i>).</td>
  </tr>
  <tr>
    <td width="156"><img src="images/principle-4.svg" width="130" alt=""></td>
    <td><b>4. First apart, then together.</b><br>Each agent follows its own line until the last answer has been tested. Then all of them work on one selected algorithm and combine what each one found (<i>Join</i>).</td>
  </tr>
  <tr>
    <td width="156"><img src="images/principle-5.svg" width="130" alt=""></td>
    <td><b>5. The search does not judge its own result.</b><br>The final algorithm is selected on instances that no agent used (<i>Compare</i>).</td>
  </tr>
</table>

## The numbers

[LLaMEA](https://github.com/XAI-liacs/LLaMEA) shows the model its best program and asks for a new one at every step, and LLaMEA-HPO also tunes the parameters of each program. On the 24 functions, in 5 dimensions, with the same model and 100 calls for each system, the final algorithms of SwarmRefine score 22 % higher than those of LLaMEA and 17 % higher than those of LLaMEA-HPO. With only 3 agents, in about the processor hours of LLaMEA (at most 4.0 for a run, against 3.6, in the paper's table), they still score 12 % higher than LLaMEA's.

<p align="center">
  <img src="images/scores.svg" width="100%" alt="The final score of every run in 5 dimensions, with the mean of each system and its interval.">
</p>

<sub>Each sphere is the final algorithm of one run. The line is the mean and the band its 95 % interval.</sub>

The scores of every program on every function are in `results/scores.csv`, and one command computes the numbers of the paper from them:

```bash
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

The intervals are of 95 %. The tuned CMA-ES, the highest score of the table, is a reference that people designed. In the second difference, LLaMEA's algorithms also start again when they end early and stay inside the bounds, as those of SwarmRefine do.

The programs are here too. This takes the final algorithm of one of the runs and scores it on three instances:

```bash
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
| `images/` | the logo and the pictures of this page |
| `tests/` | `pip install pytest` and `python -m pytest tests`, about fifteen minutes with four cores |

The code is under the MIT license. The files of `baselines/` build on LLaMEA, whose license is in `LICENSE-LLaMEA`.
