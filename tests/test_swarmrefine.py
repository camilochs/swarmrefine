"""python -m pytest tests     about five minutes with 4 cores; nothing calls a model."""

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import server  # noqa: E402

from swarmrefine import evaluator, swarm  # noqa: E402


def command(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def events(folder, kind):
    lines = [json.loads(x) for f in sorted(folder.glob("agent-*.jsonl")) for x in open(f)]
    return [x for x in lines if x["event"] == kind]


@pytest.fixture(scope="session")
def live(tmp_path_factory):
    """A run that asks a server for its algorithms."""
    folder = tmp_path_factory.mktemp("live") / "run"
    s = server.serve(0, os.path.join(ROOT, "recordings", "520.json.gz"))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    code, out = command(
        "-m",
        "swarmrefine.swarm",
        "--folder",
        folder,
        "--agents",
        4,
        "--minutes",
        2.5,
        "--calls",
        8,
        "--url",
        url,
        "--model",
        "none",
    )
    s.shutdown()
    assert code == 0, out
    return folder


@pytest.fixture(scope="session")
def recorded(tmp_path_factory):
    """A run on the first six algorithms of a recording."""
    d = tmp_path_factory.mktemp("recorded")
    with gzip.open(os.path.join(ROOT, "recordings", "500.json.gz"), "rt") as f:
        xs = [x for x in json.load(f) if x["items"]][:6]
    with gzip.open(d / "short.json.gz", "wt") as f:
        json.dump(xs, f)
    code, out = command(
        "-m",
        "swarmrefine.swarm",
        "--folder",
        d / "run",
        "--agents",
        4,
        "--minutes",
        1.5,
        "--recording",
        d / "short.json.gz",
        "--recording-scale",
        0.05,
    )
    assert code == 0, out
    return d / "run"


def test_live_run(live):
    code, out = command("-m", "swarmrefine.check", live)
    assert code == 0 and "PASS" in out, out
    assert len(events(live, "call")) == 8
    assert events(live, "repaired") and events(live, "algorithm failed")
    assert len(events(live, "joined")) == 4
    assert "class Assembled" in (live / "final_algorithm.py").read_text()


def test_recorded_run(recorded):
    code, out = command("-m", "swarmrefine.check", recorded)
    assert code == 0 and "PASS" in out, out
    assert len(events(recorded, "joined")) == 4


def test_final_algorithm_runs_by_itself(live, tmp_path):
    shutil.copy(live / "final_algorithm.py", tmp_path / "final_algorithm.py")
    use = "from final_algorithm import Assembled; print(Assembled(budget=2000, dim=5)(lambda x: float(((x - 1) ** 2).sum())))"
    r = subprocess.run([sys.executable, "-c", use], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0 and float(r.stdout) < 1, r.stdout + r.stderr


def spoil(run, tmp_path, change):
    """A copy of a run with one line of its record changed."""
    folder = tmp_path / "copy"
    shutil.copytree(run, folder)
    path = sorted((folder / "ledger").glob("ledger-*.jsonl"))[0]
    lines = [json.loads(x) for x in open(path)]
    assert change(lines)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return command("-m", "swarmrefine.check", folder)


def decision(lines):
    x = next(x for x in lines if x["t"] == "decision" and x["n"])
    x["ok"] = not x["ok"]
    return True


def factor(lines):
    x = next(x for x in lines if x["t"] == "change")
    for p, (c, v) in x["theta"].items():
        if v is not None and v != x["from"][p][1]:
            x["theta"][p] = [c, [y * 3 for y in v]]
            return True


def call(lines):
    lines.append(next(x for x in lines if x["t"] == "call"))
    return True


@pytest.mark.parametrize(
    "change, rule",
    [
        (decision, "accepted if and only if it gains"),
        (factor, "Change moves one parameter"),
        (call, "no call twice"),
    ],
)
def test_the_checker_finds_a_changed_record(recorded, tmp_path, change, rule):
    code, out = spoil(recorded, tmp_path, change)
    assert code == 1 and rule in out, out


def test_a_score_of_the_paper(tmp_path):
    """The first two functions of one final algorithm, with 75 runs each, to the last decimal."""
    code, text = command("results/program.py", "systems", "SwarmRefine", 520, 72)
    program, _, row = text.rpartition("{")
    (tmp_path / "a.py").write_text(program)
    assert "'instances': '60326-60350', 'seeds': '421-423'" in row
    with open(os.path.join(ROOT, "results", "scores.csv")) as f:
        head, *rows = [x.rstrip("\n").split(",") for x in f]
    stored = next(
        dict(zip(head, r))
        for r in rows
        if r[:2] == ["systems", "SwarmRefine"] and r[2] == "72" and r[4] == "520"
    )
    code, out = command(
        "-m",
        "swarmrefine.score",
        tmp_path / "a.py",
        "--instances",
        "60326-60350",
        "--seeds",
        "421-423",
        "--functions",
        "1-2",
    )
    assert code == 0, out
    got = dict(re.findall(r"(f\d+) ([\d.]+)", out))
    assert [float(got[f]) for f in ("f1", "f2")] == [float(stored[f]) for f in ("f1", "f2")]


def test_the_tables():
    code, out = command("results/tables.py")
    assert code == 0 and "0.5466  ±0.0113" in out and "+0.0975  [+0.0735, +0.1215]" in out, out


def test_a_program_cannot_reach_the_optimum():
    for line in ("func.__closure__", "getattr(func, 'x')", "func.optimum", "import os"):
        text = f"import numpy as np\nclass A:\n    def __init__(self, budget, dim): pass\n    def __call__(self, func):\n        {line}\n"
        name, bad = evaluator.check_method(text)
        assert name is None and bad


def test_arguments():
    with pytest.raises(SystemExit, match="at least 3 agents"):
        swarm.arguments(["--folder", "x", "--agents", "2", "--model", "m"])
    with pytest.raises(SystemExit, match="--model or --recording"):
        swarm.arguments(["--folder", "x", "--agents", "3"])
