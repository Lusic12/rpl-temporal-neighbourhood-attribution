#!/usr/bin/env python3
"""Inference cost of each detector on one CPU thread, as a gateway would run it.

    python -m rpl_shift.cost --pool data/pools/radar.pt --out results/cost_radar.json

For every architecture the script builds the model of Table 4 (neural models
untrained: their cost does not depend on the weights), feeds the test windows
of one unseen-network fold one window at a time, and reports the parameter
count and size of the weights, and the median and 95th-percentile latency per
window. Trees are fitted on the training part first, because
their size depends on the data.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from iotj_data import Pool, collate, make_split

from .gnn_baselines import GNNBaseline
from .model import LocalDeviationNet
from .simple_models import GRU, MLP

NEURAL = {"mlp": 1, "gru_l8": 8, "gcn": 1, "gat": 1, "gatv2": 1, "sage": 1,
          "local_dev_self_l64": 64, "local_dev_l64": 64, "local_dev_l8": 8}


def build(tag: str, in_dim: int, n_cls: int):
    if tag.startswith("local_dev"):
        return LocalDeviationNet(in_dim, n_cls, relational="none" if "self" in tag else "deviation")
    if tag in ("gcn", "gat", "gatv2", "sage"):
        return GNNBaseline(tag, in_dim, n_cls)
    return GRU(in_dim, n_cls) if tag.startswith("gru") else MLP(in_dim, n_cls)


def latency(fn, graphs, warmup: int = 20) -> tuple[float, float]:
    for g in graphs[:warmup]:
        fn(g)
    times = []
    for g in graphs:
        t0 = time.perf_counter()
        fn(g)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return statistics.median(times), times[int(0.95 * (len(times) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--windows", type=int, default=500, help="test windows timed per model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    pool = Pool.load(args.pool)
    in_dim, n_cls = len(pool.feature_names), len(pool.class_names)
    out = {"dataset": pool.dataset, "threads": 1, "rows": []}

    for tag, hist in NEURAL.items():
        split = make_split(pool, mode="topology", fold=args.fold, history=hist,
                           edge_scope="self_only" if tag in ("mlp", "gru_l8") or "self" in tag else "factual_1hop")
        graphs = split.test[:args.windows]
        model = build(tag, in_dim, n_cls).eval()
        @torch.no_grad()
        def run(g, model=model):
            b = collate([g])
            model(b.x, b.edge_index, b.edge_attr, edge_type=b.edge_type, x_seq=b.x_seq, seq_mask=b.seq_mask)

        med, p95 = latency(run, graphs)
        out["rows"].append({"model": tag, "parameters": sum(p.numel() for p in model.parameters()),
                            "ms_per_window_median": med, "ms_per_window_p95": p95,
                            "weights_kb": sum(p.numel() * p.element_size() for p in model.parameters()) / 1024.0,
                            "nodes_per_window": statistics.mean(g.num_nodes for g in graphs)})
        print(out["rows"][-1], flush=True)

    import xgboost as xgb
    from .baselines import table
    for tag, lags, nbr in (("xgboost_lags1", 1, False), ("xgboost_nbr_lags8", 8, True)):
        split = make_split(pool, mode="topology", fold=args.fold, history=lags,
                           edge_scope="factual_1hop" if nbr else "self_only")
        x, y = table(split.train, lags, nbr)
        xv, yv = table(split.val, lags, nbr)
        clf = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=8, tree_method="hist",
                                early_stopping_rounds=100, n_jobs=1, objective="multi:softprob", num_class=n_cls)
        clf.fit(x, y, eval_set=[(xv, yv)], verbose=False)
        graphs = split.test[:args.windows]
        med, p95 = latency(lambda g: clf.predict_proba(table([g], lags, nbr)[0]), graphs)
        booster = clf.get_booster()
        out["rows"].append({"model": tag, "trees": booster.num_boosted_rounds() * n_cls,
                            "model_size_kb": len(booster.save_raw("ubj")) / 1024.0,
                            "ms_per_window_median": med, "ms_per_window_p95": p95})
        print(out["rows"][-1], flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
