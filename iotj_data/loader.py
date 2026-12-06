"""Turn a pool into scaled train/val/test graphs with causal node histories."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from . import splits
from .pool import PART_CODE, PART_NAME, SELF_LOOP, Pool
from .scaler import PowerScaler

EDGE_SCOPES = ("factual_1hop", "self_only")
HISTORY_SCOPES = ("trace", "partition")
MODES = {"random": 1, "temporal": 2, "topology": 3}


class Graph:
    """One window of one run. Attribute names follow the group's training code."""

    __slots__ = ("x", "y", "edge_index", "edge_type", "node_ids", "x_seq", "seq_mask",
                 "run", "window", "group", "pool_index", "edge_dim", "dt_seq", "nbr_seq")

    def __init__(self, **fields: Any):
        self.dt_seq = None
        self.nbr_seq = None
        for name, value in fields.items():
            setattr(self, name, value)

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def edge_attr(self) -> torch.Tensor:
        """Numeric edge descriptors are masked in the locked protocol."""
        return torch.zeros(self.edge_index.shape[1], self.edge_dim)

    def __repr__(self) -> str:
        return f"Graph(run={self.run!r}, window={self.window}, nodes={self.num_nodes}, edges={self.edge_index.shape[1]})"


class GraphBatch:
    """Several graphs concatenated into one disjoint graph."""

    _TENSORS = ("x", "y", "edge_index", "edge_attr", "edge_type", "x_seq", "seq_mask",
                "batch", "ptr", "node_ids", "window", "dt_seq")

    def __init__(self, runs: list[str], **tensors: torch.Tensor):
        self.runs = runs
        for name in self._TENSORS:
            setattr(self, name, tensors[name])

    @property
    def num_graphs(self) -> int:
        return len(self.runs)

    def to(self, device: Any, non_blocking: bool = False) -> "GraphBatch":
        for name in self._TENSORS:
            setattr(self, name, getattr(self, name).to(device, non_blocking=non_blocking))
        return self

    def pin_memory(self) -> "GraphBatch":
        for name in self._TENSORS:
            setattr(self, name, getattr(self, name).pin_memory())
        return self


def collate(graphs: Sequence[Graph]) -> GraphBatch:
    sizes = torch.tensor([g.num_nodes for g in graphs], dtype=torch.int64)
    ptr = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(sizes, 0)])
    edge_index = torch.cat([g.edge_index + int(off) for g, off in zip(graphs, ptr[:-1])], dim=1)
    return GraphBatch(
        runs=[g.run for g in graphs],
        x=torch.cat([g.x for g in graphs]),
        y=torch.cat([g.y for g in graphs]),
        edge_index=edge_index,
        edge_attr=torch.zeros(edge_index.shape[1], graphs[0].edge_dim),
        edge_type=torch.cat([g.edge_type for g in graphs]),
        x_seq=torch.cat([g.x_seq for g in graphs]),
        seq_mask=torch.cat([g.seq_mask for g in graphs]),
        dt_seq=torch.cat([g.dt_seq if g.dt_seq is not None else torch.ones_like(g.seq_mask, dtype=g.x.dtype) for g in graphs]),
        batch=torch.repeat_interleave(torch.arange(len(graphs)), sizes),
        ptr=ptr,
        node_ids=torch.cat([g.node_ids for g in graphs]),
        window=torch.tensor([g.window for g in graphs], dtype=torch.int64),
    )


def build_history(x: torch.Tensor, node_ids: torch.Tensor, run: torch.Tensor,
                  window: torch.Tensor, block: torch.Tensor, length: int, *, return_dt: bool = False
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-padded history of each node's own past observations.

    For every row, ``x_seq[row, -1]`` is the row itself and ``x_seq[row, -1 - k]``
    is the same node's k-th previous observation inside the same
    ``(block, run)``. Rows with ``block < 0`` are neither targets nor history.
    Nothing later than a row's own window ever enters its history.
    """
    n, d = x.shape
    seq = torch.zeros(n, length, d, dtype=x.dtype)
    mask = torch.zeros(n, length, dtype=torch.bool)
    dt = torch.zeros(n, length, dtype=x.dtype)
    b_all = block.numpy()
    active = np.flatnonzero(b_all >= 0)
    if active.size == 0:
        return (seq, mask, dt) if return_dt else (seq, mask)
    b, r, v, w = b_all[active], run.numpy()[active], node_ids.numpy()[active], window.numpy()[active]
    order = np.lexsort((w, v, r, b))
    b, r, v, w = b[order], r[order], v[order], w[order]
    first = np.ones(order.size, dtype=bool)
    first[1:] = (b[1:] != b[:-1]) | (r[1:] != r[:-1]) | (v[1:] != v[:-1])
    if np.any(~first[1:] & (w[1:] <= w[:-1])):
        raise ValueError("A node appears twice in the same window of a run")
    idx = np.arange(order.size)
    pos = idx - np.maximum.accumulate(np.where(first, idx, 0))
    rows = torch.from_numpy(active[order])
    xs = x[rows]
    seq_sorted = torch.zeros(order.size, length, d, dtype=x.dtype)
    mask_sorted = torch.zeros(order.size, length, dtype=torch.bool)
    dt_sorted = torch.zeros(order.size, length, dtype=x.dtype)
    for j in range(length):
        back = length - 1 - j
        valid = pos >= back
        target = torch.from_numpy(idx[valid])
        seq_sorted[target, j] = xs[target - back]
        mask_sorted[target, j] = True
        dt_sorted[target, j] = 1
        if j > 0:
            has_previous = mask_sorted[target, j-1]
            selected = target[has_previous]
            if selected.numel():
                indices = selected.numpy() - back
                dt_sorted[selected, j] = torch.as_tensor(w[indices] - w[indices-1], dtype=x.dtype)
    seq[rows] = seq_sorted
    mask[rows] = mask_sorted
    dt[rows] = dt_sorted
    return (seq, mask, dt) if return_dt else (seq, mask)


@dataclass
class SplitData:
    train: list[Graph]
    val: list[Graph]
    test: list[Graph]
    extra: dict[str, list[Graph]]  # test-only groups that were never split
    meta: dict[str, Any]
    scaler: PowerScaler

    def parts(self) -> dict[str, list[Graph]]:
        return {"train": self.train, "val": self.val, "test": self.test}

    def fingerprint(self) -> str:
        """Short hash of which sample went to which part. Two splits with the
        same fingerprint have identical train, validation and test sets, so
        quote it next to every result."""
        digest = hashlib.sha256()
        for name, graphs in self.parts().items():
            for g in graphs:
                digest.update(f"{name}|{g.run}|{g.window}\n".encode("utf-8"))
        return digest.hexdigest()[:12]

    def manifest(self) -> dict[str, Any]:
        """Sample IDs of every part, for saving next to results."""
        ids = {name: [[g.run, g.window] for g in graphs] for name, graphs in self.parts().items()}
        return {**{k: v for k, v in self.meta.items() if k != "scaler"}, "sample_ids_by_split": ids}

    def summary(self) -> str:
        m = self.meta
        head = f"{m['dataset']} | level {m['level']} ({m['name']})"
        if m["split_info"].get("cut_by") == "targets":
            head += " | cut by node targets"
        if m["split_info"].get("max_window") is not None:
            head += f" | windows <= {m['split_info']['max_window']}"
        if m.get("fold") is not None:
            head += f" | fold {m['fold']}/{m['n_folds']}"
        head += f" | split {m['split_fingerprint']}"
        lines = [head]
        for part in splits.PARTS:
            c = m["counts"][part]
            lines.append(f"  {part:5} {c['graphs']:>6} graphs {c['node_targets']:>7} nodes  "
                         f"runs {c['runs']:>3}  groups {c['groups']}")
        for name, graphs in self.extra.items():
            lines.append(f"  extra {len(graphs):>6} graphs (group {name}, test only)")
        for warning in m["warnings"]:
            lines.append(f"  ! {warning}")
        return "\n".join(lines)


def _short(names: list[str], limit: int = 6) -> str:
    return ",".join(names) if len(names) <= limit else f"{len(names)} groups"


def make_split(pool: Pool, level: int | None = None, *, mode: str | None = None,
               fold: int = 0, seed: int = 42,
               history: int = 8, history_scope: str = "trace",
               edge_scope: str = "factual_1hop", only_groups: Sequence[str] | None = None,
               max_window: int | None = None, cut_by: str | None = None,
               legacy: str | None = None, val_group_override: str | None = None,
               source_matched_temporal: bool = False) -> SplitData:
    """Split ``pool`` and return ready-to-train graphs.

    mode           the task by name: "random" (level 1), "temporal" (level 2) or
                   "topology" (level 3). Give either ``mode`` or ``level``.
    level          1 random windows, 2 chronological, 3 unseen group (layout or simulation).
    fold           which group is held out at level 3.
    seed           assignment seed (level 1, and the group order or validation runs at
                   level 3). It is separate from the optimizer seed.
    history        number of past observations per node, the current window included.
    history_scope  "trace": a node's history is its true preceding windows in the run,
                   whichever part they fall in. Only features are carried over, never
                   labels, and never anything from the future.
                   "partition": history is rebuilt from the windows of the same part
                   only, as in the group's earlier caches.
    edge_scope     "factual_1hop" keeps observed relations; "self_only" keeps self loops.
    only_groups    restrict levels 1 and 2 to some groups (for example one RADAR ID).
    max_window     restrict levels 1 and 2 to windows up to this one.
    cut_by         where level 2 puts its boundaries: "windows" (70/15/15 of the window
                   count) or "targets" (70/15/15 of the node targets). Defaults to the
                   pool's own setting; ROUT-4 uses "targets" because its trace thins out.
    legacy         name of a split recorded in the pool; reproduces that assignment
                   instead of computing a new one.

    The scaler is always fitted on the training nodes only.
    """
    if edge_scope not in EDGE_SCOPES:
        raise ValueError(f"edge_scope must be one of {EDGE_SCOPES}")
    if history_scope not in HISTORY_SCOPES:
        raise ValueError(f"history_scope must be one of {HISTORY_SCOPES}")
    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        if level not in (None, MODES[mode]):
            raise ValueError("mode and level disagree")
        level = MODES[mode]
    if history < 1:
        raise ValueError("history must be at least 1 (the current window)")
    cols = pool.index_columns()
    if legacy is not None:
        if legacy not in pool.legacy:
            raise KeyError(f"{legacy!r} is not recorded in this pool; available: {sorted(pool.legacy)}")
        parts = [PART_NAME.get(int(c)) for c in pool.legacy[legacy]]
        info: dict[str, Any] = {"level": int(legacy[4]) if legacy[:4] == "tier" and legacy[4:5].isdigit() else None,
                                "name": f"legacy {legacy}", "unit": "recorded sample IDs", "seed": None}
        for part in splits.PARTS:
            if part not in parts:
                raise ValueError(f"Legacy split {legacy!r} has an empty {part} part")
    else:
        if level is None:
            raise ValueError("Give a level, or the name of a legacy split")
        parts, info = splits.assign(
            level=level, fold=fold, seed=seed, level3=pool.level3, only_groups=only_groups,
            max_window=max_window, cut_by=cut_by or pool.split_defaults.get("cut_by", "windows"),
            sizes=pool.graph_sizes(), val_group_override=val_group_override, **cols)

    if source_matched_temporal:
        if level != 3 or legacy is not None or pool.level3.get("mode") != "group":
            raise ValueError("Source-matched continuation requires primary group holdout")
        original_info = dict(info)
        test_groups = set(info["groups_by_part"]["test"])
        temporal_parts, _ = splits.assign(level=2, cut_by=cut_by or pool.split_defaults.get("cut_by", "windows"),
                                          sizes=pool.graph_sizes(), **cols)
        parts = [temporal_parts[i] if cols["groups"][i] in test_groups else ("train" if p=="train" else None)
                 for i, p in enumerate(parts)]
        splits.validate(parts, cols["runs"], cols["windows"], cols["groups"], 2)
        info.update(level=2, name="source-matched temporal continuation", condition="source_matched_temporal",
                    source_holdout_info=original_info,
                    groups_by_part={part: sorted({cols["groups"][i] for i,p in enumerate(parts) if p==part}) for part in splits.PARTS})

    code = torch.tensor([PART_CODE.get(p, -1) if p else -1 for p in parts], dtype=torch.int64)
    graph_of_node = pool.graph_of_node()
    node_part = code[graph_of_node]

    scaler = PowerScaler().fit(pool.x[node_part == PART_CODE["train"]])
    x = scaler.transform(pool.x)
    if not torch.isfinite(x).all():
        raise ValueError("Scaling produced non-finite features")

    if history_scope == "trace":
        block = torch.zeros(pool.num_nodes, dtype=torch.int64)
    else:
        block = node_part.clone()
        block[pool.extra[graph_of_node]] = len(PART_CODE)
    x_seq, seq_mask, dt_seq = build_history(x, pool.node_ids, pool.run_idx[graph_of_node],
                                    pool.window[graph_of_node], block, history, return_dt=True)

    # Gap scale is fitted from training graph timestamps only, never from held-out runs.
    source_steps=[]
    for run_name in sorted(set(cols["runs"])):
        ws=sorted(cols["windows"][i] for i,p in enumerate(parts) if p=="train" and cols["runs"][i]==run_name)
        source_steps.extend(b-a for a,b in zip(ws,ws[1:]) if b>a)
    dt_unit=float(np.median(source_steps)) if source_steps else 1.0
    first_valid=seq_mask & (seq_mask.cumsum(1)==1)
    dt_seq=torch.where(first_valid,torch.ones_like(dt_seq),dt_seq/dt_unit)

    def graph(i: int) -> Graph:
        a, b = int(pool.node_ptr[i]), int(pool.node_ptr[i + 1])
        ea, eb = int(pool.edge_ptr[i]), int(pool.edge_ptr[i + 1])
        edge_index, edge_type = pool.edge_index[:, ea:eb], pool.edge_type[ea:eb]
        if edge_scope == "self_only":
            keep = edge_type == SELF_LOOP
            edge_index, edge_type = edge_index[:, keep], edge_type[keep]
        return Graph(x=x[a:b], y=pool.y[a:b], edge_index=edge_index, edge_type=edge_type,
                     node_ids=pool.node_ids[a:b], x_seq=x_seq[a:b], seq_mask=seq_mask[a:b],
                     run=cols["runs"][i], window=cols["windows"][i], group=cols["groups"][i],
                     pool_index=i, edge_dim=pool.edge_dim, dt_seq=dt_seq[a:b])

    by_part: dict[str, list[Graph]] = {p: [] for p in splits.PARTS}
    extra: dict[str, list[Graph]] = {}
    for i, part in enumerate(parts):
        if part is not None:
            by_part[part].append(graph(i))
        elif cols["extra"][i]:
            extra.setdefault(cols["groups"][i], []).append(graph(i))

    counts, support, warnings = {}, {}, []
    n_classes = len(pool.class_names)
    for part, graphs in by_part.items():
        y = torch.cat([g.y for g in graphs])
        hist = torch.bincount(y, minlength=n_classes).tolist()
        support[part] = dict(zip(pool.class_names, hist))
        counts[part] = {"graphs": len(graphs), "node_targets": int(y.numel()),
                        "runs": len({g.run for g in graphs}),
                        "groups": _short(sorted({g.group for g in graphs}))}
        missing = [name for name, k in support[part].items() if k == 0]
        if missing:
            warnings.append(f"{part} has no sample of: {', '.join(missing)}")

    meta = {
        "dataset": pool.dataset, "level": info.get("level"), "name": info["name"],
        "mode": {v: k for k, v in MODES.items()}.get(info.get("level")),
        "unit": info.get("unit"), "fold": info.get("fold"), "n_folds": info.get("n_folds"),
        "split_seed": info.get("seed"), "split_info": info, "legacy": legacy,
        "history_length": history, "history_scope": history_scope, "edge_scope": edge_scope,
        "dt_unit_from_training_graph_steps":dt_unit, "dt_interpretation":"gap / median positive training graph timestamp gap; first valid position 1",
        "class_names": pool.class_names, "feature_names": pool.feature_names,
        "edge_dim": pool.edge_dim, "counts": counts, "class_support_by_split": support,
        "extra_groups": {name: len(graphs) for name, graphs in extra.items()},
        "scaling": "PowerScaler (Yeo-Johnson + z-score) fitted on training nodes only",
        "scaler": scaler.state_dict(), "warnings": warnings,
        "pool_provenance": pool.provenance,
    }
    split = SplitData(train=by_part["train"], val=by_part["val"], test=by_part["test"],
                      extra=extra, meta=meta, scaler=scaler)
    if source_matched_temporal:
        meta["mode"] = "source_matched_temporal"
    meta["split_fingerprint"] = split.fingerprint()
    return split


def make_loaders(split: SplitData, batch_size: int = 128, *, seed: int = 0,
                 num_workers: int = 0, pyg: bool = False):
    """Return ``(train, val, test)`` data loaders. Only the training loader shuffles.

    With ``pyg=True`` the loaders are torch_geometric loaders over ``Data``
    objects, for code written against the group's existing pipeline.
    """
    generator = torch.Generator().manual_seed(seed)
    if pyg:
        from torch_geometric.loader import DataLoader as PygLoader
        skip = ["node_ids", "run_key", "window_key"]
        return tuple(
            PygLoader(to_pyg(graphs), batch_size=batch_size, shuffle=(name == "train"),
                      generator=generator if name == "train" else None,
                      num_workers=num_workers, exclude_keys=skip)
            for name, graphs in split.parts().items())
    return tuple(
        torch.utils.data.DataLoader(graphs, batch_size=batch_size, shuffle=(name == "train"),
                                    generator=generator if name == "train" else None,
                                    num_workers=num_workers, collate_fn=collate)
        for name, graphs in split.parts().items())


def to_pyg(graphs: Sequence[Graph]) -> list:
    """Convert to torch_geometric ``Data`` with the group's attribute names."""
    from torch_geometric.data import Data
    return [Data(x=g.x, y=g.y, edge_index=g.edge_index, edge_attr=g.edge_attr,
                 edge_type=g.edge_type, node_ids=g.node_ids, x_seq=g.x_seq,
                 seq_mask=g.seq_mask, run_key=g.run, window_key=g.window) for g in graphs]


def late_slice(graphs: Sequence[Graph], pool: Pool) -> list[Graph]:
    """Keep the graphs that level 2 would place in test (the last 15% of each run).

    Scoring a level-3 test set on this slice compares it with level 2 on the
    same stretch of time: the only difference left is whether the model saw
    that network during training.
    """
    parts, _ = splits.assign(level=2, cut_by=pool.split_defaults.get("cut_by", "windows"),
                             sizes=pool.graph_sizes(), **pool.index_columns())
    late = {i for i, part in enumerate(parts) if part == "test"}
    return [g for g in graphs if g.pool_index in late]
