"""Reads the folder of a run and takes every decision again from its record.

    python -m swarmrefine.check runs/one

It prints what it looked at and PASS, or the rules that are broken and in how many cases (exit code 1)."""

import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np

from .evaluator import TEST_SECONDS, assemble, measure
from .swarm import FIRST_TEST, Board, Record, estimates, identity, joins, program, read_recording, values_of


def lines(pattern):
    return [json.loads(line) for f in sorted(glob.glob(pattern)) for line in open(f)]


def plain(theta):
    """A configuration as it is on the board: JSON turns its tuples into lists."""
    return {p: (c, None if x is None else tuple(x)) for p, (c, x) in theta.items()}


def halving(tests):
    """The order of a sequential halving, from the scores that each configuration got: in every round, the half with the highest
    means over the tests made so far goes on."""
    left, order, n = list(range(len(tests))), [], 1
    while len(left) > 1:
        left.sort(key=lambda k: -np.mean(tests[k][:n]))
        keep = (len(left) + 1) // 2
        left, order, n = left[:keep], left[keep:] + order, 2 * n
    return left + order


class Check:
    def __init__(self, folder):
        self.folder = folder
        self.broken = collections.Counter()
        self.seen = collections.Counter()
        with open(sorted(glob.glob(folder + "/config-*.json"))[0]) as f:
            self.config = argparse.Namespace(**json.load(f))
        os.environ["SWARMREFINE_DIM"] = str(self.config.dim)
        self.events = lines(folder + "/agent-*.jsonl")
        self.ledger = lines(folder + "/ledger/ledger-*.jsonl")
        self.common_ledger = lines(folder + "/common/ledger/ledger-*.jsonl")
        self.board = Board(folder + "/board", earliest=True).read()
        self.common = argparse.Namespace(configurations={})
        if os.path.isdir(folder + "/common/board"):
            self.common = Board(folder + "/common/board").read()
        self.components = self.board.components

    def rule(self, text, holds):
        self.broken[text] += not holds

    def of(self, event):
        return [x for x in self.events if x["event"] == event]

    def values(self, component, values):
        return values_of(self.components[component]["code"]) if values is None else tuple(values)

    # -------------------- the changes of the agents while they work apart
    def apart(self):
        known = self.board.configurations
        tests = collections.defaultdict(dict)  # {(agent, configuration): {instance: score}}
        changes, decided = {}, {}
        for x in self.ledger:
            key = x.get("agent"), x.get("id")
            if x["t"] == "test":
                tests[key].setdefault(x["i"], x["mean"])
            elif x["t"] == "change":
                self.seen["changes, apart"] += 1
                changes.setdefault(key, x)
                self.one_parameter(x)
                parent = known.get(x["parent"])
                self.rule(
                    "a change starts from a configuration of the board",
                    parent and plain(parent["theta"]) == plain(x["from"]),
                )
                own = parent and (
                    parent["parent"] is None or decided.get((x["agent"], x["parent"]), {}).get("ok")
                )
                self.rule(
                    "while apart, an agent changes the initial configurations and what it accepted itself",
                    own,
                )
            elif x["t"] == "decision":
                self.rule(
                    "a change is decided once, by the agent that made it",
                    key in changes and key not in decided,
                )
                decided[key] = x
        for key, x in decided.items():
            old = tests[key[0], changes[key]["parent"]]
            # the first n: a configuration is tested again later, as the parent of other changes, and that decided nothing
            gains = [round(v - old[j], 9) for j, v in tests[key].items() if j in old][: x["n"]]
            self.seen["accepted, apart"] += x["ok"]
            self.rule(
                "a change is accepted if and only if it gains",
                x["ok"] == bool(gains and min(gains) > 0) and len(gains) == x["n"],
            )
        accepted = {i for (_, i), x in decided.items() if x["ok"]}
        self.on_the_board(accepted, known)

    def one_parameter(self, x):
        old, new = plain(x["from"]), plain(x["theta"])
        same_code = set(old) == set(new) and all(old[p][0] == new[p][0] for p in old)
        moved = [
            (a, b)
            for p in old
            if same_code
            for a, b in zip(self.values(*old[p]), self.values(*new[p]))
            if a != b
        ]
        self.rule("Change moves one parameter", len(moved) == 1 and identity(x["algorithm"], new) == x["id"])
        factors = [abs(math.log2(b / a)) for a, b in moved if type(a) is float]
        self.rule("Change multiplies or divides by 2 at most", all(f <= 1 + 1e-6 for f in factors))
        self.rule("no change without the piece Change", "change" not in self.config.without)

    def on_the_board(self, accepted, known):
        there = {i for i, x in known.items() if x["parent"] is not None}
        ended = os.path.exists(self.folder + "/final.json")
        self.rule(
            "a change is on the board if and only if it was accepted",
            accepted == there if ended else accepted <= there,
        )

    # -------------------- the common record
    def together(self):
        known = self.common.configurations
        tests = collections.defaultdict(dict)
        parents, decided = collections.defaultdict(set), {}
        for x in self.common_ledger:
            if x["t"] == "test":
                tests[x["id"]].setdefault(x["i"], x["mean"])
            elif x["t"] == "change":
                self.seen["changes, together"] += 1
                parents[x["id"]].add(x["parent"])
                old, new = plain(x["from"]), plain(x["theta"])
                parent = known.get(x["parent"])
                self.rule(
                    "a change starts from a configuration of the board",
                    parent and plain(parent["theta"]) == old,
                )
                self.rule(
                    "a move changes the configuration",
                    new != old and identity(x["algorithm"], new) == x["id"],
                )
            elif x["t"] == "decision":
                self.rule("a change is decided once", x["id"] in parents and x["id"] not in decided)
                decided[x["id"]] = x
        for i, x in decided.items():
            # Two agents may make the same change from different parents, so the decision has to follow from one of them.
            gains = [
                [round(v - tests[p][j], 9) for j, v in tests[i].items() if j in tests[p]] for p in parents[i]
            ]
            self.seen["accepted, together"] += x["ok"]
            self.rule("a change is accepted if and only if it gains", any(self.follows(x, g) for g in gains))
        self.on_the_board({i for i, x in decided.items() if x["ok"]}, known)
        for x in known.values():
            self.rule(
                "only the moves asked for", x["parent"] is None or x["how"] in self.config.moves.split(",")
            )

    @staticmethod
    def follows(x, gains):
        if not x["ok"]:
            return x["n"] == 0 or any(g <= 0 for g in gains)
        if x["n"] == 1:
            return any(g > 0 and abs(g - x["gain"]) < 1e-6 for g in gains)
        return sum(g > 0 for g in gains) >= x["n"]

    def joining(self):
        """Every answer has been tested; then one algorithm is selected; then all the agents go to the common record."""
        joined = self.of("joined")
        marked = os.path.exists(self.folder + "/mark.json")
        if not joins(self.config):
            self.rule("no common record without Join", not marked and not joined)
            return
        expected = len(read_recording(self.config)) if self.config.recording else self.config.calls
        came = [x["minutes"] for x in self.of("call")]
        if not marked:
            late = len(came) < expected or max(came) > self.config.minutes - 2
            self.rule("the agents join once every answer has been tested", late)
            return
        with open(self.folder + "/mark.json") as f:
            mark = json.load(f)
        self.rule(
            "the agents join once every answer has been tested",
            mark["calls"] >= expected and max(came) <= mark["minutes"] + 0.01,
        )
        self.rule(
            "no agent joins before the selection", all(x["minutes"] >= mark["minutes"] - 0.05 for x in joined)
        )
        if not os.path.exists(self.folder + "/selected.json"):
            return
        with open(self.folder + "/selected.json") as f:
            selected = json.load(f)
        self.seen["agents that joined"] = len(joined)
        ended = selected["minutes"] + selected["seconds"] / 60 < self.config.minutes - 5
        self.rule("every agent joins", len(joined) == self.config.total or not ended)
        for x in self.common.configurations.values():
            self.rule(
                "the common record holds the selected algorithm", x["algorithm"] == selected["algorithm"]
            )

    # -------------------- the calls, the repairs and the result
    def calls(self):
        done = [x["number"] for x in self.ledger if x["t"] == "call"]
        self.seen["calls"] = len(done)
        self.rule(
            "no call twice, and no more than asked for", len(set(done)) == len(done) <= self.config.calls
        )

    def repairs(self):
        repaired = {x["id"] for x in self.of("repaired")}
        changed = {c["algorithm"] for i, c in self.components.items() if i.endswith(".1")}
        self.seen["algorithms repaired"] = len(changed)
        if not self.config.recording:  # recorded answers come repaired
            self.rule("a component changes only in a repair", repaired == changed)
        for x in self.board.configurations.values():
            if x["parent"] is None and x["algorithm"] in changed:
                out = measure(program(x["theta"], self.components), FIRST_TEST, TEST_SECONDS)
                self.rule("a repaired algorithm runs", not isinstance(out, str))

    def result(self):
        try:
            with open(self.folder + "/final.json") as f:
                y = json.load(f)
            with open(self.folder + "/final_algorithm.py") as f:
                code = f.read()
        except FileNotFoundError:
            self.rule("there is a final algorithm", False)
            return
        ids, order, tests = y["ids"], y["order"], y["tests"]
        known = {**self.common.configurations, **self.board.configurations}
        first = len(ids) - y["common"]  # those after it come from the common record
        algorithms = {x["algorithm"] for x in self.board.configurations.values()}
        self.seen["configurations in the final comparison"] = len(ids)
        self.rule(
            "the final comparison has every algorithm", {known[i]["algorithm"] for i in ids} == algorithms
        )
        self.rule(
            "the final comparison has as many others",
            first == min(2 * len(algorithms), len(self.board.configurations)),
        )
        self.rule("the final algorithm is the first of the order", y["id"] == ids[order[0]])
        self.rule(
            "final_algorithm.py is that configuration",
            assemble(program(known[y["id"]]["theta"], self.components), "Algorithm") == code,
        )
        self.rule("the order follows from the tests", order == halving(tests))
        self.common.components = self.components
        apart = estimates(self.board, Record(self.folder + "/ledger", 9999).read())
        common = (
            estimates(self.common, Record(self.folder + "/common/ledger", 9999).read()) if y["common"] else {}
        )
        for k, (i, e) in enumerate(zip(ids, y["estimates"])):
            got = (apart if k < first else common).get(i)
            self.rule(
                "the estimates follow from the record", got and np.allclose(got, e, rtol=1e-9, atol=1e-12)
            )

    def run(self):
        self.apart()
        if self.common.configurations:
            self.together()
        self.joining()
        self.calls()
        self.repairs()
        self.result()
        self.seen["errors of an agent"] = len(self.of("AGENT ERROR"))
        self.rule("no error of an agent", not self.seen["errors of an agent"])
        return {k: v for k, v in self.broken.items() if v}


def main():
    ap = argparse.ArgumentParser(
        prog="python -m swarmrefine.check", description="Checks the record of a run."
    )
    ap.add_argument("folder", help="the folder given to swarmrefine.swarm")
    folder = ap.parse_args().folder
    if not glob.glob(folder + "/config-*.json"):
        sys.exit(f"{folder} holds no run")
    c = Check(folder)
    broken = c.run()
    for k, v in c.seen.items():
        print(f"{v:6d}  {k}")
    for k, v in broken.items():
        print(f"BROKEN {v} times: {k}")
    if not broken:
        print("PASS")
    sys.exit(bool(broken))


if __name__ == "__main__":
    main()
