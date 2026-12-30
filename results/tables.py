"""The numbers of the paper's tables and figures, computed from scores.csv and scores-combined.csv.

    python results/tables.py

A score is the mean of the 24 functions. Intervals are at 95 %, with Student's t. Two systems on the same recorded answers are
compared run by run, with the exact sign-flip test on the 20 differences; two systems with runs of their own, with a permutation
test of the runs and Welch's test, and the larger p counts."""

import csv
import itertools
import os

import numpy as np
from scipy import stats

FUNCTIONS = [f"f{j}" for j in range(1, 25)]
SWARM, LLAMEA, HPO, ALONE = "SwarmRefine", "LLaMEA", "LLaMEA-HPO", "Model alone"


def read():
    """{(experiment, dimension, system, agents, calls): {run: score}}"""
    out = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scores.csv")) as f:
        for r in csv.DictReader(f):
            key = r["experiment"], int(r["dim"]), r["system"], r["agents"], r["calls"]
            out.setdefault(key, {})[int(r["run"])] = float(np.mean([float(r[f]) for f in FUNCTIONS]))
    return out


SCORES = read()


def get(experiment, system, agents="", calls="100", dim=5):
    return SCORES[experiment, dim, system, str(agents), calls]


def half(x):
    return stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** 0.5


def sign_flip(d):
    """Exact two-sided p of the mean of d when every difference may have either sign."""
    k = len(d) // 2
    a = np.array(list(itertools.product((1, -1), repeat=k))) @ d[:k]
    b = np.sort(np.array(list(itertools.product((1, -1), repeat=len(d) - k))) @ d[k:])
    t = abs(d.sum()) - 1e-12
    beyond = np.searchsorted(b, -t - a, "right") + len(b) - np.searchsorted(b, t - a, "left")
    return beyond.sum() / 2 ** len(d)


def permutation(x, y):
    """Exact two-sided p of the difference of the means, over every way to share the runs between the two systems.

    A score is a whole number of steps of 1 / 240,000 (24 functions, four decimals), so the ways that give each sum are counted
    by adding the runs one at a time."""
    n, m = len(x), len(y)
    z = np.rint(np.concatenate([x, y]) * 240_000).astype(int)
    z -= z.min()
    ways = np.zeros((n + 1, np.sort(z)[-n:].sum() + 1))  # ways[k, s]: groups of k runs that sum s
    ways[0, 0] = 1
    for v in z:
        for k in range(n, 0, -1):
            ways[k, v:] += ways[k - 1, : ways.shape[1] - v]
    s = np.arange(ways.shape[1])
    beyond = abs(s * m - (z.sum() - s) * n) >= abs(z[:n].sum() * m - z[n:].sum() * n)
    return ways[n][beyond].sum() / ways[n].sum()


def paired(x, y):
    runs = sorted(x)
    assert runs == sorted(y)
    d = np.array([x[r] - y[r] for r in runs])
    return d.mean(), d.mean() - half(d), d.mean() + half(d), sign_flip(d), f"{(d > 0).sum()}/{len(d)}"


def unpaired(x, y):
    x, y = (np.array(list(v.values())) for v in (x, y))
    t = stats.ttest_ind(x, y, equal_var=False)
    c = t.confidence_interval(0.95)
    return x.mean() - y.mean(), c.low, c.high, max(t.pvalue, permutation(x, y)), ""


def show(name, r, p=None):
    p = r[3] if p is None else p
    p = "< 0.00001" if p < 1e-5 else f"= {p:.5f}"
    print(f"  {name:46s} {r[0]:+.4f}  [{r[1]:+.4f}, {r[2]:+.4f}]  p {p}  {r[4]}")


def holm(ps):
    out, top = {}, 0.0
    for k, i in enumerate(sorted(ps, key=ps.get)):
        top = max(top, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = top
    return out


def systems():
    print("Table 3. Final score in 5 dimensions, half of its interval, and lowest run")
    rows = [(SWARM, 72), (SWARM, 5), (SWARM, 3), (HPO, ""), (LLAMEA, ""), (ALONE, 72)]
    for system, agents in rows:
        x = list(get("systems", system, agents).values())
        name = f"{system}, {agents} agents" if system == SWARM else system
        print(f"  {name:46s} {np.mean(x):.4f}  ±{half(x):.4f}  {min(x):.4f}  {len(x)} runs")
    print(f"  {'Tuned CMA-ES':46s} {get('systems', 'Tuned CMA-ES', calls='')[0]:.4f}")
    ours = get("systems", SWARM, 72)
    tests = {
        "72 agents - LLaMEA": unpaired(ours, get("systems", LLAMEA)),
        "72 agents - LLaMEA, our restart and bounds": unpaired(
            ours, get("systems", LLAMEA + ", our restart and bounds")
        ),
        "72 agents - LLaMEA-HPO": unpaired(ours, get("systems", HPO)),
        "72 agents - Model alone": paired(ours, get("systems", ALONE, 72)),
        "5 agents - LLaMEA": unpaired(get("systems", SWARM, 5), get("systems", LLAMEA)),
        "3 agents - LLaMEA": unpaired(get("systems", SWARM, 3), get("systems", LLAMEA)),
    }
    corrected = holm({k: r[3] for k, r in tests.items()})
    print("Differences, with the p of Holm's correction over the six")
    for k, r in tests.items():
        show(k, r, corrected[k])


def combined():
    print("Table 3, column Combined. Final score on 100 combinations of the functions, in 5 dimensions")
    scores = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scores-combined.csv")) as f:
        for r in csv.DictReader(f):
            mean = float(np.mean([float(r[f"c{k}"]) for k in range(100, 200)]))
            scores.setdefault((r["system"], r["agents"]), {})[int(r["run"] or 0)] = mean
    for (system, agents), x in sorted(scores.items(), key=lambda s: -np.mean(list(s[1].values()))):
        name = f"{system}, {agents} agents" if system == SWARM else system
        print(f"  {name:46s} {np.mean(list(x.values())):.4f}  {len(x)} runs")
    ours = scores[SWARM, "72"]
    show("72 agents - LLaMEA", unpaired(ours, scores[LLAMEA, ""]))
    show("72 agents - LLaMEA-HPO", unpaired(ours, scores[HPO, ""]))
    show("72 agents - Model alone", paired(ours, scores[ALONE, "72"]))


def dimensions():
    print("Table 4. Scores in 10 and 20 dimensions")
    for d in (10, 20):
        x, y = (get("dimensions", s, a, dim=d) for s, a in ((SWARM, 72), (LLAMEA, "")))
        print(
            f"  refined in 5 D, scored in {d} D: {np.mean(list(x.values())):.4f} and LLaMEA {np.mean(list(y.values())):.4f}"
        )
        show(f"{SWARM} - {LLAMEA}, {d} D", unpaired(x, y))
    x, y = (get("dimensions", f"{SWARM}, refined in {d} D", 72, dim=20) for d in (20, 5))
    print(
        f"  scored in 20 D, refined in 20 D {np.mean(list(x.values())):.4f} and in 5 D {np.mean(list(y.values())):.4f}"
    )
    show("refined in 20 D - refined in 5 D", paired(x, y))


def pieces():
    print("Figure 5. SwarmRefine minus SwarmRefine without a piece, on the same recorded answers")
    whole = get("pieces", SWARM, 72)
    for piece in ("Change", "Choose", "Join", "Compare", "Repair"):
        # without Change the agents have nothing to join, so its difference is taken from SwarmRefine without Join
        base = get("pieces", f"{SWARM} without Join", 72) if piece == "Change" else whole
        show(piece, paired(base, get("pieces", f"{SWARM} without {piece}", 72)))
    show(
        "Join, with the record of one agent",
        paired(whole, get("pieces", f"{SWARM}, Join with the record of one agent", 72)),
    )


def agents():
    print("Figure 6. Score by number of agents, with and without Join")
    sizes = (3, 5, 9, 18, 36, 72)
    for system in (SWARM, f"{SWARM} without Join"):
        print(
            f"  {system:26s}",
            *(f"{n}: {np.mean(list(get('agents', system, n).values())):.4f} " for n in sizes),
        )
    x = np.log2(sizes) - np.mean(np.log2(sizes))
    runs = sorted(get("agents", SWARM, 72))
    slope = np.array([sum(u * get("agents", SWARM, n)[r] for u, n in zip(x, sizes)) / (x @ x) for r in runs])
    m, h = slope.mean(), half(slope)
    show(
        "gain each time the agents double",
        (m, m - h, m + h, sign_flip(slope), f"{(slope > 0).sum()}/{len(slope)}"),
    )


def calls():
    print("Figure 4 and Table 3. Score after 10, 25, 50, 75 and 100 calls (SwarmRefine without Join)")
    for system, a in ((f"{SWARM} without Join", 72), (HPO, ""), (LLAMEA, ""), (ALONE, 72)):
        x = [get("calls", system, a, k) for k in ("10", "25", "50", "75")]
        x.append(get("calls", system, a) if "Join" in system else get("systems", system, a))
        print(f"  {system:26s}", *(f"{np.mean(list(v.values())):.4f}" for v in x))


def others():
    print("Other comparisons on recorded answers")
    show(
        "the swarm on the algorithms of LLaMEA",
        paired(
            get("algorithms of LLaMEA", "Swarm on the algorithms of LLaMEA", 72),
            get("algorithms of LLaMEA", LLAMEA + ", in the code of the swarm"),
        ),
    )
    show(
        "calls over half of the time left - all at once",
        paired(
            get("call schedule", SWARM, 72), get("call schedule", SWARM + ", every call at the start", 72)
        ),
    )
    for m in ("Qwen3-Coder-Next", "Kimi K2.5"):
        x, y = get("models", f"{SWARM}, {m}", 72), get("models", f"{ALONE}, {m}", 72)
        print(
            f"  {m}: as written {np.mean(list(y.values())):.4f}, refined {np.mean(list(x.values())):.4f}, {len(x)} recordings"
        )


if __name__ == "__main__":
    for part in (systems, combined, dimensions, pieces, agents, calls, others):
        part()
        print()
