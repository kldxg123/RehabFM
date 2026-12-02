"""Recompute external accuracy and task-level wins, ties and losses."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent / "results"


def read(name, method=None):
    with (DATA / name).open(encoding="utf-8") as stream:
        return {r["task"]: (int(r["correct"]), int(r["total"])) for r in csv.DictReader(stream)
                if r["task"] != "inhouse" and (method is None or r["method"] == method)}


baseline = read("Baseline_By_Task.csv", "adapted_extratrees")
assert len(baseline) == 22
for name in ("Transformer_By_Task.csv", "Joint_By_Task.csv"):
    result = read(name)
    assert result.keys() == baseline.keys()
    assert all(result[t][1] == baseline[t][1] for t in result)
    correct, total = map(sum, zip(*result.values()))
    delta = [result[t][0] - baseline[t][0] for t in result]
    print(name, correct, total, round(100 * correct / total, 2),
          "wins/ties/losses", sum(d > 0 for d in delta), delta.count(0), sum(d < 0 for d in delta))
