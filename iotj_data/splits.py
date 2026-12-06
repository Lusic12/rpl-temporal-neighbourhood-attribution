"""Train/val/test assignment for the three evaluation levels. Pure Python.

Level 1, random:        windows are drawn at random inside each run.
Level 2, chronological: inside each run the first 70% of windows train, the
                        next 15% validate, the last 15% test.
Level 3, unseen group:  whole groups (a network layout, or a simulation) are
                        held out. Test and validation never share a group with
                        training.

Levels 1 and 2 always use the same population and the same 70/15/15 sizes, so
the only thing that differs between them is the assignment rule.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import random
from collections import defaultdict
from typing import Any, Sequence

PARTS = ("train", "val", "test")


class LevelUnavailable(ValueError):
    """The dataset cannot support the requested level."""


def stable_seed(*parts: Any) -> int:
    """A seed that depends only on its arguments, not on iteration order."""
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def cut(n: int) -> tuple[int, int, int]:
    """70/15/15 sizes; the rounding rule matches the group's earlier protocol."""
    n_train = math.floor(0.70 * n)
    n_val = math.floor(0.15 * n)
    return n_train, n_val, n - n_train - n_val


def assign(runs: Sequence[str], windows: Sequence[int], groups: Sequence[str],
           strata: Sequence[str], extra: Sequence[bool], *, level: int, fold: int = 0,
           seed: int = 42, level3: dict[str, Any] | None = None,
           only_groups: Sequence[str] | None = None, max_window: int | None = None,
           cut_by: str = "windows", sizes: Sequence[int] | None = None,
           val_group_override: str | None = None
           ) -> tuple[list[str | None], dict[str, Any]]:
    """Return one of ``"train" | "val" | "test" | None`` per graph, plus a
    description of the split. ``None`` marks graphs outside the split: the
    test-only ``extra`` graphs, groups excluded by ``only_groups``, and windows
    after ``max_window``.

    ``cut_by="targets"`` places the level-2 boundaries at 70% and 85% of each
    run's node targets (``sizes``) instead of its window count. Use it for a
    run whose traffic thins out over time, where the last 15% of windows would
    hold almost no samples.

    ``level3`` describes how a dataset holds out groups:
    ``{"mode": "group", "n_folds": k, "shuffle": bool}`` rotates whole groups
    through test and validation; ``{"mode": "run", "val_fraction": f}`` holds
    out one group for test and takes whole runs of the remaining groups for
    validation, stratified by ``(group, stratum)``.
    """
    n = len(runs)
    if not (len(windows) == len(groups) == len(strata) == len(extra) == n):
        raise ValueError("Index columns differ in length")
    if cut_by not in ("windows", "targets"):
        raise ValueError("cut_by must be 'windows' or 'targets'")
    if cut_by == "targets" and (sizes is None or len(sizes) != n):
        raise ValueError("cut_by='targets' needs the node count of every graph")
    if level in (1, 2):
        keep = set(only_groups) if only_groups is not None else None
        eligible = [not extra[i] and (keep is None or groups[i] in keep)
                    and (max_window is None or windows[i] <= max_window) for i in range(n)]
    elif level == 3:
        if only_groups is not None or max_window is not None:
            raise ValueError("only_groups and max_window apply to levels 1 and 2")
        eligible = [not extra[i] for i in range(n)]
    else:
        raise ValueError(f"level must be 1, 2 or 3, not {level!r}")
    if not any(eligible):
        raise ValueError("No graph is eligible for this split")

    parts: list[str | None] = [None] * n
    info: dict[str, Any] = {"level": level, "seed": seed if level != 2 else None}
    by_run: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        if eligible[i]:
            by_run[runs[i]].append(i)

    if level in (1, 2):
        for run in sorted(by_run):
            items = sorted(by_run[run], key=lambda i: windows[i])
            if level == 1:
                random.Random(stable_seed("level1", seed, run)).shuffle(items)
            n_train, n_val, _ = cut(len(items))
            if level == 2 and cut_by == "targets":
                cumulative = list(itertools.accumulate(sizes[i] for i in items))
                total = cumulative[-1]
                n_train = sum(c <= 0.70 * total for c in cumulative)
                n_val = sum(0.70 * total < c <= 0.85 * total for c in cumulative)
            for i in items[:n_train]:
                parts[i] = "train"
            for i in items[n_train:n_train + n_val]:
                parts[i] = "val"
            for i in items[n_train + n_val:]:
                parts[i] = "test"
        info["name"] = "random windows" if level == 1 else "chronological"
        info["unit"] = "window inside each run"
        info["cut_by"] = cut_by if level == 2 else "windows"
        info["max_window"] = max_window
        info["groups"] = sorted({groups[i] for i in range(n) if eligible[i]})
        validate(parts, runs, windows, groups, level)
        return parts, info

    if not level3:
        raise LevelUnavailable("This dataset has a single network, so level 3 does not exist for it")
    group_of_run = {run: groups[items[0]] for run, items in by_run.items()}
    names = sorted(set(group_of_run.values()))
    mode = level3["mode"]
    if mode == "group":
        n_folds = int(level3["n_folds"])
        if n_folds < 3 or len(names) < n_folds:
            raise ValueError(f"Need at least 3 folds and {n_folds} groups; have {len(names)} groups")
        order = list(names)
        if level3.get("shuffle"):
            random.Random(stable_seed("level3-groups", seed)).shuffle(order)
        chunks = [order[k::n_folds] for k in range(n_folds)]
        if not 0 <= fold < n_folds:
            raise ValueError(f"fold must be in [0, {n_folds})")
        test_groups, val_groups = set(chunks[fold]), set(chunks[(fold - 1) % n_folds])
        if val_group_override is not None:
            if val_group_override not in names or val_group_override in test_groups:
                raise ValueError("Validation override must name a source group outside test")
            val_groups = {val_group_override}
        part_of_run = {run: "test" if g in test_groups else "val" if g in val_groups else "train"
                       for run, g in group_of_run.items()}
    elif mode == "run":
        if val_group_override is not None:
            raise ValueError("val_group_override requires group-based holdout")
        n_folds = len(names)
        if n_folds < 2:
            raise ValueError("Need at least two groups to hold one out")
        if not 0 <= fold < n_folds:
            raise ValueError(f"fold must be in [0, {n_folds})")
        test_groups = {names[fold]}
        stratum_of_run = {run: strata[items[0]] for run, items in by_run.items()}
        cells: dict[tuple[str, str], list[str]] = defaultdict(list)
        for run, g in group_of_run.items():
            if g not in test_groups:
                cells[(g, stratum_of_run[run])].append(run)
        fraction = float(level3.get("val_fraction", 0.15))
        min_runs = int(level3.get("min_runs_for_val", 4))
        val_runs: set[str] = set()
        for key in sorted(cells):
            members = sorted(cells[key])
            if len(members) < min_runs:
                continue  # too few runs to spare one; the cell stays in training
            random.Random(stable_seed("level3-val", seed, fold, *key)).shuffle(members)
            val_runs.update(members[:max(1, round(fraction * len(members)))])
        if not val_runs:
            raise ValueError("No run could be held out for validation")
        part_of_run = {run: "test" if g in test_groups else "val" if run in val_runs else "train"
                       for run, g in group_of_run.items()}
        info["val_runs"] = sorted(val_runs)
    else:
        raise ValueError(f"Unknown level-3 mode {mode!r}")

    for run, items in by_run.items():
        for i in items:
            parts[i] = part_of_run[run]
    info.update({
        "name": level3.get("name", "unseen group"), "unit": level3.get("unit", "group"),
        "fold": fold, "n_folds": n_folds,
        "groups_by_part": {p: sorted({g for run, g in group_of_run.items() if part_of_run[run] == p})
                           for p in PARTS},
        "runs_by_part": {p: sum(1 for r in part_of_run.values() if r == p) for p in PARTS},
    })
    validate(parts, runs, windows, groups, level, group_disjoint=(mode == "group"))
    return parts, info


def validate(parts: Sequence[str | None], runs: Sequence[str], windows: Sequence[int],
             groups: Sequence[str], level: int, *, group_disjoint: bool = True) -> None:
    """Raise if an assignment breaks the rule of its level."""
    used = [i for i, p in enumerate(parts) if p is not None]
    for p in PARTS:
        if not any(parts[i] == p for i in used):
            raise ValueError(f"The {p} part is empty")
    by_run: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in used:
        by_run[runs[i]][parts[i]].append(windows[i])
    if level == 2:
        for run, d in by_run.items():
            last = -math.inf
            for p in PARTS:
                if d.get(p):
                    if min(d[p]) <= last:
                        raise ValueError(f"Run {run}: {p} windows are not after the earlier part")
                    last = max(d[p])
    if level == 3:
        for run, d in by_run.items():
            if len(d) != 1:
                raise ValueError(f"Run {run} is spread over {sorted(d)}")
        owner: dict[str, set[str]] = defaultdict(set)
        for i in used:
            owner[groups[i]].add(parts[i])
        test_groups = {g for g, ps in owner.items() if "test" in ps}
        for g in test_groups:
            if owner[g] != {"test"}:
                raise ValueError(f"Test group {g} also appears in {sorted(owner[g] - {'test'})}")
        if group_disjoint:
            for g, ps in owner.items():
                if len(ps) != 1:
                    raise ValueError(f"Group {g} is spread over {sorted(ps)}")
