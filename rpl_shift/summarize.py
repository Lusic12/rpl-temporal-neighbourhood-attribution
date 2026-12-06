#!/usr/bin/env python3
"""Collect every metrics.json under a directory into one Markdown table.

    python -m rpl_shift.summarize results/runs > results/summary.md

A cell is the mean and standard deviation of test Macro-F1 over all finished
runs of that model in that mode (folds and seeds together), with the number of
runs. The ``topology, late`` column scores the unseen-network runs on the
windows the temporal mode tests on, so it and the ``temporal`` column share
their test targets. Runs on different split fingerprints are never mixed inside a cell
without being counted: the ``splits`` column shows how many distinct splits
the row covers.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

MODES = ("random", "temporal", "topology")


def cell(values: list[float]) -> str:
    if not values:
        return "—"
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.3f} ± {spread:.3f} (n={len(values)})"


def main(root: str) -> None:
    runs = defaultdict(lambda: defaultdict(list))  # dataset -> (tag, mode) -> results
    latest = {}  # one result per (dataset, model, mode, fold, seed): the most recently written
    for path in sorted(Path(root).rglob("metrics.json"), key=lambda q: q.stat().st_mtime):
        r = json.loads(path.read_text())
        latest[(r["dataset"], path.parent.name, r["mode"], r.get("fold"), r.get("optimizer_seed"))] = r
    for (dataset, tag, mode, _, _), r in latest.items():
        runs[dataset][(tag, mode)].append(r)
    print("# Test Macro-F1 by model and mode\n")
    print("Mean ± standard deviation over finished runs (folds and seeds); `far` is the mean test "
          "false-alarm rate at the threshold fixed on validation for 5%. `topology, late` scores the "
          "unseen-network runs on the temporal test windows.\n")
    for dataset, table in sorted(runs.items()):
        print(f"## {dataset}\n")
        print("| model | " + " | ".join(MODES) + " | topology, late | far (random / temporal / topology) | splits |")
        print("|---|" + "---|" * (len(MODES) + 3))
        tags = sorted({tag for tag, _ in table})
        best = {m: max((statistics.mean(x["test"]["macro_f1"] for x in table[(t, m)]) for t in tags if table.get((t, m))),
                       default=None) for m in MODES}
        for tag in tags:
            cells, fars, prints = [], [], set()
            for mode in MODES:
                rs = table.get((tag, mode), [])
                text = cell([x["test"]["macro_f1"] for x in rs])
                if rs and best[mode] is not None and abs(statistics.mean(x["test"]["macro_f1"] for x in rs) - best[mode]) < 1e-12:
                    text = f"**{text}**"
                cells.append(text)
                far = [x["test"]["false_alarm_rate"] for x in rs if x["test"].get("false_alarm_rate") is not None]
                fars.append(f"{statistics.mean(far):.3f}" if far else "—")
                prints |= {x["split_fingerprint"] for x in rs}
            late = cell([x["test_late_slice"]["macro_f1"] for x in table.get((tag, "topology"), []) if "test_late_slice" in x])
            print(f"| {tag} | " + " | ".join(cells) + f" | {late} | {' / '.join(fars)} | {len(prints)} |")
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
