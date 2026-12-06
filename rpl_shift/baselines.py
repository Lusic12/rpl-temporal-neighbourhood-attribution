#!/usr/bin/env python3
"""Tree baselines on exactly the same splits as the neural models. Run on the server.

    python -m rpl_shift.baselines --pool data/pools/radar.pt --mode topology --fold 4 --model xgboost

Each node target becomes one row. ``--lags 1`` uses the current window only;
``--lags N`` appends the node's N-1 previous observations (zeros where the
history is shorter), which gives a tree the same past a sequence model sees.
Rows contain nothing from neighbours unless ``--neighbours`` is given; then
each row also gets the mean and maximum of the current window over the node's
one-hop neighbours, its own value minus that mean, and its neighbour count.
That tree sees the neighbourhood information without message passing.
XGBoost stops early on the validation part; the test part is scored once.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from iotj_data import Pool, late_slice, make_split

from .controls import neighbour_summary, rewire, changed_fraction
from .neighbour_history import current_edge_history, attach_summary_history
from .evaluation import drop_features, evaluate as audited_score, provenance
from .train import git_commit, macro_f1, score


def table(graphs, lags: int, neighbours: bool = False, summary_mode: str = "full", deduplicate=False, neighbour_history="current", history_mask=False) -> tuple[np.ndarray, np.ndarray]:
    """Rows are node targets; columns are the last ``lags`` steps, newest first,
    then the neighbourhood summary if asked for."""
    def row(g):
        own = g.x_seq[:, -lags:].flip(1).reshape(g.num_nodes, -1)
        if history_mask:
            own=torch.cat([own,g.seq_mask[:,-lags:].flip(1).to(own.dtype)],dim=1)
        if not neighbours:
            return own
        if neighbour_history == "current_edges":
            if summary_mode != "full": raise ValueError("current-edge histories require full summaries")
            return torch.cat([own,current_edge_history(g,lags,deduplicate)],dim=1)
        if neighbour_history == "summary_history":
            if g.nbr_seq is None: raise ValueError("Past-graph summaries must be attached before table construction")
            return torch.cat([own,g.nbr_seq],dim=1)
        summary = neighbour_summary(g, deduplicate=deduplicate)
        if summary_mode == "degree":
            summary = summary[:, -1:]
        elif summary_mode == "statistics":
            summary = summary[:, :-1]
        return torch.cat([own, summary], dim=1)
    x = torch.cat([row(g) for g in graphs])
    return x.numpy(), torch.cat([g.y for g in graphs]).numpy()


def build(model: str, n_classes: int, args):
    import xgboost as xgb
    if model == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(objective="multiclass", num_class=n_classes,
             n_estimators=args.trees, learning_rate=args.lr, max_depth=args.max_depth,
             num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             random_state=args.seed, n_jobs=args.threads, verbosity=-1)
    common = dict(tree_method="hist", device=args.device, random_state=args.seed, max_depth=args.max_depth,
                  objective="multi:softprob", num_class=n_classes, n_jobs=args.threads)
    if model == "xgboost" and getattr(args,"eval_metric","mlogloss") == "macro_f1":
        import numpy as np
        from sklearn.metrics import f1_score
        def macro_f1_metric(y_true, prediction):
            return float(f1_score(y_true, prediction.argmax(axis=1), labels=np.arange(n_classes), average="macro",zero_division=0))
        return xgb.XGBClassifier(n_estimators=args.trees, learning_rate=args.lr, subsample=0.8,
             colsample_bytree=0.8, eval_metric=macro_f1_metric,
             callbacks=[xgb.callback.EarlyStopping(rounds=args.patience,metric_name="macro_f1_metric",
                                                  data_name="validation_0",maximize=True,save_best=True)], **common)
    if model == "xgboost":
        return xgb.XGBClassifier(n_estimators=args.trees, learning_rate=args.lr, subsample=0.8,
                                 colsample_bytree=0.8, early_stopping_rounds=args.patience,
                                 eval_metric="mlogloss", **common)
    return xgb.XGBRFClassifier(n_estimators=args.trees, subsample=0.8, colsample_bynode=0.8, **common)


def run(args) -> dict:
    pool = Pool.load(args.pool)
    drop_features(pool, args.drop_feature)
    split = make_split(pool, mode=args.mode, fold=args.fold, seed=args.split_seed,
                       history=max(args.lags, 1), edge_scope="factual_1hop" if args.neighbours else "self_only",
                       val_group_override=args.val_group, source_matched_temporal=args.source_matched_temporal)
    edges_changed = None
    if args.edges != "true":
        if not args.neighbours:
            raise ValueError("Edge perturbation requires --neighbours")
        original_test = split.test
        split.train, split.val, split.test = (rewire(g, args.split_seed, args.edges)
                                              for g in (split.train, split.val, split.test))
        split.extra = {k: rewire(g, args.split_seed, args.edges) for k, g in split.extra.items()}
        edges_changed = changed_fraction(original_test, split.test)
    if args.lag_neighbours:
        if args.neighbour_history != "current": raise ValueError("Choose one neighbour-history mode")
        args.neighbour_history="summary_history"
    if args.neighbour_history != "current" and not args.neighbours:
        raise ValueError("Neighbour history requires --neighbours")
    if args.neighbour_history == "summary_history":
        attach_summary_history(split,args.lags,args.dedup_edges,args.summary_mode)
    def rows(graphs):
        return table(graphs,args.lags,args.neighbours,args.summary_mode,args.dedup_edges,args.neighbour_history,args.history_mask)
    names = pool.class_names
    normal = [n.lower() for n in names].index("normal")
    x_train, y_train = rows(split.train)
    x_val, y_val = rows(split.val)
    counts = np.bincount(y_train, minlength=len(names)).astype(np.float64)
    class_weight = np.minimum(np.sqrt(counts.sum() / (len(names) * np.maximum(counts, 1.0))), args.max_class_weight)
    model = build(args.model, len(names), args)
    started = time.time()
    fit = dict(sample_weight=class_weight[y_train])
    if args.model == "xgboost":
        fit.update(eval_set=[(x_val, y_val)], verbose=False)
    if args.model == "lightgbm":
        import lightgbm as lgb
        fit.update(eval_set=[(x_val,y_val)],callbacks=[lgb.early_stopping(args.patience,verbose=False)],eval_metric="multi_logloss")
    model.fit(x_train, y_train, **fit)

    def evaluate(graphs, threshold=None):
        x, y = rows(graphs)
        prob = torch.from_numpy(np.asarray(model.predict_proba(x), dtype=np.float32))
        return torch.from_numpy(y), prob, threshold

    y_v, p_v, _ = evaluate(split.val)
    normal_scores = 1.0 - p_v[y_v == normal, normal]
    threshold = float(torch.quantile(normal_scores, 1.0 - args.target_far)) if normal_scores.numel() else None
    def assess(graphs, tag, predictions=None):
        y, p = predictions if predictions is not None else evaluate(graphs)[:2]
        path = Path(args.out) / f"predictions_{tag}.npz" if args.out and args.save_predictions else None
        return audited_score(graphs, y, p, names, normal, threshold, path)

    result = {
        "commit": git_commit(), "model": args.model, "dataset": pool.dataset, "mode": split.meta["mode"],
        "level": split.meta["level"], "fold": split.meta["fold"], "n_folds": split.meta["n_folds"],
        "split_fingerprint": split.meta["split_fingerprint"], "optimizer_seed": args.seed,
        "settings": {k: v for k, v in vars(args).items() if k != "out"},
        "best_iteration": getattr(model, "best_iteration", None), "seconds": round(time.time() - started, 1),
        "alarm_threshold_from_validation": threshold,
        "val": assess(split.val, "val", (y_v, p_v)),
        "test": assess(split.test, "test"),
        "extra": {group: assess(graphs, f"extra_{group}")
                  for group, graphs in split.extra.items()},
        "counts": split.meta["counts"], "warnings": split.meta["warnings"],
        "test_relations_changed": edges_changed,
    }
    result["test_by_group"] = {
        group: assess([g for g in split.test if g.group == group], f"group_{group}")
        for group in sorted({g.group for g in split.test})
    }
    if split.meta["level"] == 3:
        result["test_late_slice"] = assess(late_slice(split.test, pool), "late")
    result["provenance"] = provenance(args.pool, split, pool.feature_names, args.out)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if args.save_predictions:
            if args.model == "lightgbm":
                model.booster_.save_model(str(out / "model.txt"))
            else:
                model.save_model(out / "model.ubj")
        (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", required=True)
    ap.add_argument("--eval-metric", choices=["mlogloss","macro_f1"], default="mlogloss")
    ap.add_argument("--dedup-edges", action="store_true")
    ap.add_argument("--neighbour-history", choices=["current","summary_history","current_edges"],default="current")
    ap.add_argument("--lag-neighbours", action="store_true")
    ap.add_argument("--history-mask", action="store_true")
    ap.add_argument("--val-group", default=None)
    ap.add_argument("--source-matched-temporal", action="store_true")
    ap.add_argument("--drop-feature", action="append", default=[])
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--edges", default="true", choices=["true", "rewired", "permuted"])
    ap.add_argument("--summary-mode", default="full", choices=["full", "degree", "statistics"])
    ap.add_argument("--mode", required=True, choices=["random", "temporal", "topology"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", default="xgboost", choices=["xgboost", "xgbrf", "lightgbm"])
    ap.add_argument("--lags", type=int, default=1, help="1 = current window; N = current plus N-1 past steps")
    ap.add_argument("--neighbours", action="store_true", help="append one-hop neighbourhood statistics")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--trees", type=int, default=2000)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--max-class-weight", type=float, default=10.0)
    ap.add_argument("--target-far", type=float, default=0.05)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=int(__import__("os").environ.get("XGB_THREADS", 8)))
    ap.add_argument("--out", default=None)
    return ap


def main() -> None:
    r = run(parser().parse_args())
    print(json.dumps({k: r[k] for k in ("model", "dataset", "mode", "fold", "split_fingerprint")}
                     | {"lags": r["settings"]["lags"], "val_macro_f1": r["val"]["macro_f1"], "test_macro_f1": r["test"]["macro_f1"],
                        "test_false_alarm_rate": r["test"].get("false_alarm_rate")}))


if __name__ == "__main__":
    main()
