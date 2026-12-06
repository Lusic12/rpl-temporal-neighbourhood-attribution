"""Portable graph pools.

A pool holds every graph window of one dataset exactly once, with unscaled node
features and no train/val/test assignment. Splitting, scaling and history
building happen later (see ``loader.make_split``), so one pool serves every
evaluation level and fold.

Graphs are stored flat (CSR style) as plain tensors, so a pool loads with
``torch.load(..., weights_only=True)`` and does not depend on torch_geometric.

Edge convention (the one the group's models expect):
``edge_type == 0`` is an observed relation, ``edge_type == 1`` is the self loop,
and every node has exactly one self loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

FORMAT = "iotj_pool_v1"
OBSERVED, SELF_LOOP = 0, 1
PART_CODE = {"train": 0, "val": 1, "test": 2}
PART_NAME = {v: k for k, v in PART_CODE.items()}


def _table(values: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    names = sorted(set(values))
    return names, {name: i for i, name in enumerate(names)}


@dataclass
class Pool:
    dataset: str
    class_names: list[str]
    feature_names: list[str]
    edge_dim: int
    x: torch.Tensor           # [N, d] float32, unscaled
    y: torch.Tensor           # [N] int64
    node_ids: torch.Tensor    # [N] int64, stable within a run
    node_ptr: torch.Tensor    # [G + 1]
    edge_index: torch.Tensor  # [2, E] int64, indices local to each graph
    edge_type: torch.Tensor   # [E] int64
    edge_ptr: torch.Tensor    # [G + 1]
    run_idx: torch.Tensor     # [G] index into ``runs``
    window: torch.Tensor      # [G] time order inside the run
    group_idx: torch.Tensor   # [G] index into ``groups`` (the level-3 unit)
    stratum_idx: torch.Tensor  # [G] index into ``strata``
    extra: torch.Tensor       # [G] bool; test-only graphs that are never split
    runs: list[str]
    groups: list[str]
    strata: list[str]
    level3: dict[str, Any] | None = None
    split_defaults: dict[str, Any] = field(default_factory=dict)  # e.g. {"cut_by": "targets"}
    legacy: dict[str, torch.Tensor] = field(default_factory=dict)  # name -> int8 [G]
    provenance: dict[str, Any] = field(default_factory=dict)

    # ---- construction -------------------------------------------------
    @classmethod
    def from_graphs(cls, dataset: str, graphs: Iterable[Mapping[str, Any]], *,
                    class_names: list[str], feature_names: list[str], edge_dim: int,
                    level3: dict[str, Any] | None = None,
                    split_defaults: dict[str, Any] | None = None,
                    legacy: Mapping[str, Mapping[tuple[str, int], str]] | None = None,
                    provenance: dict[str, Any] | None = None) -> "Pool":
        """Build a pool from records with keys
        ``run, window, group, x, y, edge_index, edge_type, node_ids`` and the
        optional ``stratum`` and ``extra``. ``legacy`` maps a split name to
        ``{(run, window): "train" | "val" | "test"}``.
        """
        items = sorted(graphs, key=lambda g: (bool(g.get("extra", False)), str(g["run"]), int(g["window"])))
        if not items:
            raise ValueError("Cannot build an empty pool")
        runs, run_of = _table(str(g["run"]) for g in items)
        groups, group_of = _table(str(g["group"]) for g in items)
        strata, stratum_of = _table(str(g.get("stratum", "")) for g in items)
        node_ptr, edge_ptr = [0], [0]
        for g in items:
            node_ptr.append(node_ptr[-1] + int(g["x"].shape[0]))
            edge_ptr.append(edge_ptr[-1] + int(g["edge_index"].shape[1]))
        pool = cls(
            dataset=dataset, class_names=list(class_names), feature_names=list(feature_names),
            edge_dim=int(edge_dim),
            x=torch.cat([g["x"].to(torch.float32) for g in items]),
            y=torch.cat([g["y"].to(torch.int64) for g in items]),
            node_ids=torch.cat([g["node_ids"].to(torch.int64) for g in items]),
            node_ptr=torch.tensor(node_ptr, dtype=torch.int64),
            edge_index=torch.cat([g["edge_index"].to(torch.int64) for g in items], dim=1),
            edge_type=torch.cat([g["edge_type"].to(torch.int64) for g in items]),
            edge_ptr=torch.tensor(edge_ptr, dtype=torch.int64),
            run_idx=torch.tensor([run_of[str(g["run"])] for g in items], dtype=torch.int64),
            window=torch.tensor([int(g["window"]) for g in items], dtype=torch.int64),
            group_idx=torch.tensor([group_of[str(g["group"])] for g in items], dtype=torch.int64),
            stratum_idx=torch.tensor([stratum_of[str(g.get("stratum", ""))] for g in items], dtype=torch.int64),
            extra=torch.tensor([bool(g.get("extra", False)) for g in items], dtype=torch.bool),
            runs=runs, groups=groups, strata=strata, level3=level3,
            split_defaults=dict(split_defaults or {}), provenance=dict(provenance or {}),
        )
        for name, mapping in (legacy or {}).items():
            codes = torch.full((len(items),), -1, dtype=torch.int8)
            for i, g in enumerate(items):
                part = mapping.get((str(g["run"]), int(g["window"])))
                if part is not None:
                    codes[i] = PART_CODE[part]
            if int((codes >= 0).sum()) != len(mapping):
                raise ValueError(f"Legacy split {name!r}: {len(mapping)} sample IDs, "
                                 f"{int((codes >= 0).sum())} found in the pool")
            pool.legacy[name] = codes
        pool.check()
        return pool

    # ---- accessors ----------------------------------------------------
    @property
    def num_graphs(self) -> int:
        return int(self.run_idx.numel())

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    def run_of(self, i: int) -> str:
        return self.runs[int(self.run_idx[i])]

    def group_of(self, i: int) -> str:
        return self.groups[int(self.group_idx[i])]

    def graph_of_node(self) -> torch.Tensor:
        """[N] graph index of every node row."""
        sizes = self.node_ptr[1:] - self.node_ptr[:-1]
        return torch.repeat_interleave(torch.arange(self.num_graphs), sizes)

    def index_columns(self) -> dict[str, list]:
        """Per-graph metadata as plain Python lists, for ``splits.assign``."""
        return {
            "runs": [self.runs[i] for i in self.run_idx.tolist()],
            "windows": self.window.tolist(),
            "groups": [self.groups[i] for i in self.group_idx.tolist()],
            "strata": [self.strata[i] for i in self.stratum_idx.tolist()],
            "extra": self.extra.tolist(),
        }

    def graph_sizes(self) -> list[int]:
        """Node count of every graph."""
        return (self.node_ptr[1:] - self.node_ptr[:-1]).tolist()

    # ---- integrity ----------------------------------------------------
    def check(self) -> None:
        G, N, E = self.num_graphs, self.num_nodes, int(self.edge_type.numel())
        if self.node_ptr.numel() != G + 1 or int(self.node_ptr[-1]) != N:
            raise ValueError("node_ptr does not cover the node rows")
        if self.edge_ptr.numel() != G + 1 or int(self.edge_ptr[-1]) != E or self.edge_index.shape != (2, E):
            raise ValueError("edge_ptr does not cover the edges")
        if self.x.shape != (N, len(self.feature_names)):
            raise ValueError(f"x is {tuple(self.x.shape)}, expected ({N}, {len(self.feature_names)})")
        if not torch.isfinite(self.x).all():
            raise ValueError("Non-finite node features")
        if N and (int(self.y.min()) < 0 or int(self.y.max()) >= len(self.class_names)):
            raise ValueError("Labels outside the class map")
        sizes = self.node_ptr[1:] - self.node_ptr[:-1]
        if int(sizes.min()) < 1:
            raise ValueError("A graph has no nodes")
        edge_graph = torch.repeat_interleave(torch.arange(G), self.edge_ptr[1:] - self.edge_ptr[:-1])
        if E and (int(self.edge_index.min()) < 0 or bool((self.edge_index >= sizes[edge_graph]).any())):
            raise ValueError("edge_index points outside its graph")
        if not bool(((self.edge_type == OBSERVED) | (self.edge_type == SELF_LOOP)).all()):
            raise ValueError("edge_type must be 0 (observed relation) or 1 (self loop)")
        is_loop = self.edge_index[0] == self.edge_index[1]
        if not torch.equal(is_loop, self.edge_type == SELF_LOOP):
            raise ValueError("edge_type 1 must mark exactly the self loops")
        loops = torch.zeros(G, dtype=torch.int64).index_add_(0, edge_graph[is_loop], torch.ones(int(is_loop.sum()), dtype=torch.int64))
        if not torch.equal(loops, sizes):
            raise ValueError("Every node needs exactly one self loop")
        graph_of_node = self.graph_of_node()
        key = torch.stack([graph_of_node, self.node_ids], dim=1)
        if torch.unique(key, dim=0).shape[0] != N:
            raise ValueError("node_ids repeat inside a graph")
        sample = torch.stack([self.run_idx, self.window], dim=1)
        if torch.unique(sample, dim=0).shape[0] != G:
            raise ValueError("(run, window) is not unique")
        per_run_group = torch.unique(torch.stack([self.run_idx, self.group_idx], dim=1), dim=0)
        if per_run_group.shape[0] != len(self.runs):
            raise ValueError("A run belongs to more than one group")
        for name, codes in self.legacy.items():
            if codes.shape != (G,):
                raise ValueError(f"Legacy split {name!r} has the wrong length")

    # ---- persistence --------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sizes = self.node_ptr[1:] - self.node_ptr[:-1]
        payload = {
            "format": FORMAT, "dataset": self.dataset, "class_names": self.class_names,
            "feature_names": self.feature_names, "edge_dim": self.edge_dim,
            "x": self.x.to(torch.float32),
            "y": self.y.to(torch.int16),
            "node_ids": self.node_ids.to(torch.int32),
            "node_ptr": self.node_ptr,
            "edge_index": self.edge_index.to(torch.int16 if int(sizes.max()) < 2**15 else torch.int32),
            "edge_type": self.edge_type.to(torch.uint8),
            "edge_ptr": self.edge_ptr,
            "run_idx": self.run_idx.to(torch.int32), "window": self.window.to(torch.int32),
            "group_idx": self.group_idx.to(torch.int32), "stratum_idx": self.stratum_idx.to(torch.int32),
            "extra": self.extra, "runs": self.runs, "groups": self.groups, "strata": self.strata,
            "level3": self.level3, "split_defaults": self.split_defaults,
            "legacy": self.legacy, "provenance": self.provenance,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "Pool":
        p = torch.load(Path(path), map_location="cpu", weights_only=True)
        if p.get("format") != FORMAT:
            raise ValueError(f"{path}: not an {FORMAT} file")
        i64 = lambda name: p[name].to(torch.int64)
        pool = cls(
            dataset=p["dataset"], class_names=list(p["class_names"]),
            feature_names=list(p["feature_names"]), edge_dim=int(p["edge_dim"]),
            x=p["x"], y=i64("y"), node_ids=i64("node_ids"), node_ptr=i64("node_ptr"),
            edge_index=i64("edge_index"), edge_type=i64("edge_type"), edge_ptr=i64("edge_ptr"),
            run_idx=i64("run_idx"), window=i64("window"), group_idx=i64("group_idx"),
            stratum_idx=i64("stratum_idx"), extra=p["extra"].to(torch.bool),
            runs=list(p["runs"]), groups=list(p["groups"]), strata=list(p["strata"]),
            level3=p["level3"], split_defaults=dict(p.get("split_defaults") or {}),
            legacy=dict(p["legacy"]), provenance=dict(p["provenance"]),
        )
        pool.check()
        return pool

    def describe(self) -> str:
        core = ~self.extra
        runs_core = len(set(self.run_idx[core].tolist()))
        runs_extra = len(set(self.run_idx[self.extra].tolist()))
        groups_core = sorted({self.groups[i] for i in self.group_idx[core].tolist()})
        text = (f"{self.dataset}: {int(core.sum())} graphs in {runs_core} runs, "
                f"{len(groups_core)} groups, {self.num_nodes} node targets, "
                f"{len(self.feature_names)} features, {len(self.class_names)} classes")
        if runs_extra:
            text += f"; plus {int(self.extra.sum())} test-only graphs in {runs_extra} runs"
        return text
