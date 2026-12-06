#!/usr/bin/env python3
"""Map reconstructed RPL-IDS-Beh runs to the authors' original .testlog files.

The published CSV is one concatenation of log-derived rows, globally shuffled
with pandas ``sample(frac=1, random_state=42)``. Undoing that permutation
recovers 95 contiguous runs. Late node records distinguish logs that shared
the same initial state before their attack scenarios diverged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


KEY_COLUMNS = ("time_sec", "node_id", "parent_id", "rpl_ver", "rpl_rank",
               "dis_sent", "dio_sent", "dao_sent", "label")
TOPOLOGIES = ("cooja10-1", "cooja10-2", "cooja16-1", "cooja16-2",
              "cooja50-1", "cooja50-2")


def recover_runs(csv_path: Path) -> tuple[list[pd.DataFrame], dict[tuple[int, ...], set[int]]]:
    frame = pd.read_csv(csv_path)
    permutation = np.random.RandomState(42).permutation(len(frame))
    ordered = frame.iloc[np.argsort(permutation)].reset_index(drop=True)
    boundaries = [0, *[int(i) for i in np.flatnonzero(ordered.time_sec.diff().lt(0))], len(ordered)]
    runs = [ordered.iloc[a:b] for a, b in zip(boundaries, boundaries[1:])]
    index: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for run_id, run in enumerate(runs):
        for row in run.loc[run.time_sec >= 400, list(KEY_COLUMNS)].itertuples(index=False, name=None):
            index[tuple(map(int, row))].add(run_id)
    return runs, index


def late_log_keys(path: Path, min_minute: int = 400) -> set[tuple[int, ...]]:
    keys = set()
    with path.open(errors="replace") as handle:
        for line in handle:
            if "ids:" not in line:
                continue
            prefix, payload = line.split("ids:", 1)
            try:
                timestamp = int(prefix.split()[0])
            except (ValueError, IndexError):
                continue
            minute = timestamp // 60_000_000
            if minute < min_minute:
                continue
            main = payload.split(":", 1)[0].rstrip(",").split(",")
            try:
                # The generated CSV prepends ``minute`` to these ten raw fields;
                # label is raw field 9 and becomes CSV field 10.
                fields = [int(main[i]) for i in (0, 1, 2, 3, 4, 5, 6, 9)]
            except (ValueError, IndexError):
                continue
            keys.add((minute, *fields))
    return keys


def audit(csv_path: Path, log_root: Path) -> dict:
    runs, index = recover_runs(csv_path)
    logs = sorted(log_root.rglob("*.testlog"))
    matches = []
    for path in logs:
        scores = Counter()
        keys = late_log_keys(path)
        for key in keys:
            for run_id in index.get(key, ()):
                scores[run_id] += 1
        ranking = scores.most_common(2)
        match = ranking[0][0] if ranking else None
        matches.append({"log": path.relative_to(log_root).as_posix(),
                        "run": f"sim{match:03d}" if match is not None else None,
                        "matching_late_rows": ranking[0][1] if ranking else 0,
                        "next_best_rows": ranking[1][1] if len(ranking) > 1 else 0,
                        "late_log_keys": len(keys),
                        "topology": path.stem,
                        "scenario": path.parent.name})
    found = {m["log"] for m in matches}
    expected = {f"{scenario}/{topology}.testlog" for scenario in
                {p.parent.name for p in logs} for topology in TOPOLOGIES}
    matched_runs = [m["run"] for m in matches if m["run"]]
    source_repo = log_root.parent.parent
    commit = subprocess.run(["git", "-C", str(source_repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    source_commit = commit.stdout.strip() if commit.returncode == 0 else "unavailable"
    return {
        "source_repository_commit": source_commit,
        "published_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "published_rows": sum(len(r) for r in runs),
        "recovered_runs": len(runs), "source_logs": len(logs),
        "missing_source_logs": sorted(expected - found),
        "one_to_one": len(matched_runs) == len(runs) == len(set(matched_runs)),
        "unmatched_runs": [f"sim{i:03d}" for i in range(len(runs))
                           if f"sim{i:03d}" not in matched_runs],
        "ambiguous_logs": [m["log"] for m in matches if m["matching_late_rows"] < 20 or
                           m["matching_late_rows"] <= 2 * m["next_best_rows"]],
        "matches": matches,
    }

