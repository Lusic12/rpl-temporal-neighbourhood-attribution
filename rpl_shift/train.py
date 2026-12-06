#!/usr/bin/env python3
"""Train and evaluate one model on one split. Run on the server.

    python -m rpl_shift.train --pool data/pools/radar.pt --mode topology --fold 4 --seed 42

The model is selected on validation Macro-F1 and the test part is scored once,
with the selected weights. Everything needed to compare runs is written to
``<out>/metrics.json``: the git commit, the split fingerprint, the settings
and the scores. Weights go to ``best.pt``, which git ignores.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from iotj_data import Pool, late_slice, make_loaders, make_split
from iotj_data.loader import collate

from .directional_gate import TemporalRPLDirectionalGate
from .controls import changed_fraction, rewire
from .gnn_baselines import GNN_ARCHS, GNNBaseline, GraphSAGEGRU, LaggedGraphSAGE, LaggedGATv2
from .evaluation import drop_features, evaluate as audited_score, provenance
from .model import LocalDeviationNet
from .recipe import EMA, ORIGINAL, ClassBalancedFocalLoss, warmup_cosine
from .simple_models import GRU, MLP

ARCHS = ("local_deviation", "directional_gate", "gru", "mlp", "sage_gru", "sage_lags", "gatv2_lags") + GNN_ARCHS


def macro_f1(y: torch.Tensor, pred: torch.Tensor, n_classes: int) -> tuple[float, list[float]]:
    """Fixed-class Macro-F1: a class with no true and no predicted sample scores 0."""
    per_class = []
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum())
        denom = int((pred == c).sum()) + int((y == c).sum())
        per_class.append(2 * tp / denom if denom else 0.0)
    return sum(per_class) / n_classes, per_class


@torch.no_grad()
def predict(model, graphs, device, batch_size: int = 256):
    model.eval()
    ys, probs = [], []
    for i in range(0, len(graphs), batch_size):
        b = collate(graphs[i:i + batch_size]).to(device)
        logits = model(b.x, b.edge_index, b.edge_attr, edge_type=b.edge_type, x_seq=b.x_seq, seq_mask=b.seq_mask, **({"dt_seq": b.dt_seq} if getattr(model,"time_aware_dt",False) else {}))
        ys.append(b.y.cpu())
        probs.append(F.softmax(logits, dim=-1).cpu())
    return torch.cat(ys), torch.cat(probs)


def score(y, prob, class_names, normal: int, threshold: float | None = None) -> dict:
    f1, per_class = macro_f1(y, prob.argmax(1), len(class_names))
    out = {"macro_f1": f1, "per_class_f1": dict(zip(class_names, per_class)),
           "support": dict(zip(class_names, torch.bincount(y, minlength=len(class_names)).tolist()))}
    if threshold is not None:  # alarm rule frozen on validation
        alarm = (1.0 - prob[:, normal]) >= threshold
        attack = y != normal
        out["false_alarm_rate"] = float(alarm[~attack].float().mean()) if bool((~attack).any()) else None
        out["attack_recall"] = float(alarm[attack].float().mean()) if bool(attack.any()) else None
    return out


def git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def build_model(args, in_dim, n_classes, edge_dim=10):
    if args.arch == "local_deviation":
        model = LocalDeviationNet(in_dim, n_classes, args.hidden, temporal=args.temporal,
                                  relational=args.relational, use_absolute=not args.no_absolute,
                                  use_deviation=not args.no_deviation, count_channel=not args.no_count, dropout=args.dropout,
                                  clean_select=args.clean_select, mask_isolated=args.mask_isolated,
                                  residual_mode=args.residual_mode, time_aware_dt=args.time_aware_dt,
                                  nbr_current_only=args.nbr_current_only)
    elif args.arch == "directional_gate":  # the group's earlier model, with its original sizes
        model = TemporalRPLDirectionalGate(in_dim, edge_dim, n_classes, hidden_dim=args.hidden,
                                           dropout=args.dropout, verbose=False)
    elif args.arch in GNN_ARCHS:
        model = GNNBaseline(args.arch, in_dim, n_classes, dropout=args.dropout, num_layers=args.gnn_layers)
    elif args.arch == "sage_gru":
        model = GraphSAGEGRU(in_dim, n_classes, hidden=64, dropout=args.dropout)
    elif args.arch == "gatv2_lags":
        model = LaggedGATv2(in_dim, n_classes, history=args.history, dropout=args.dropout, num_layers=args.gnn_layers)
    elif args.arch == "sage_lags":
        model = LaggedGraphSAGE(in_dim, n_classes, history=args.history, dropout=args.dropout, num_layers=args.gnn_layers)
    elif args.arch == "gru":
        model = GRU(in_dim, n_classes, dropout=args.dropout)
    else:
        model = MLP(in_dim, n_classes, dropout=args.dropout)
    return model


def run(args) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    pool = Pool.load(args.pool)
    drop_features(pool, args.drop_feature)
    no_neighbours = args.arch in ("gru", "mlp") or (args.arch == "local_deviation" and args.relational == "none")
    split = make_split(pool, mode=args.mode, fold=args.fold, seed=args.split_seed, history=args.history,
                       edge_scope="self_only" if no_neighbours else args.edge_scope,
                       val_group_override=args.val_group, source_matched_temporal=args.source_matched_temporal)
    edges_changed = None
    if args.edges != "true":  # same windows and nodes; relations replaced by a random graph
        original_test = split.test
        split.train, split.val, split.test = (rewire(g, args.split_seed, args.edges)
                                              for g in (split.train, split.val, split.test))
        split.extra = {k: rewire(g, args.split_seed, args.edges) for k, g in split.extra.items()}
        edges_changed = changed_fraction(original_test, split.test)
    names = pool.class_names
    normal = [n.lower() for n in names].index("normal")
    in_dim = len(pool.feature_names)
    model = build_model(args, in_dim, len(names), pool.edge_dim)
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    counts = torch.tensor(list(split.meta["class_support_by_split"]["train"].values()), dtype=torch.float)
    original = args.recipe == "original"
    if original:  # the earlier DirectionalGate recipe, applied to every architecture
        o = ORIGINAL
        args.batch_size, args.lr, args.weight_decay = o["batch_size"], o["lr"], o["weight_decay"]
        criterion = ClassBalancedFocalLoss(counts, o["cb_beta"], o["focal_gamma"], o["label_smoothing"],
                                           o["weight_cap"], decoupled=args.loss_mode=="decoupled").to(device)
    else:
        weight = (counts.sum() / (len(names) * counts.clamp_min(1.0))).sqrt().clamp(max=args.max_class_weight)
        criterion = torch.nn.CrossEntropyLoss(weight=weight.to(device))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, (lambda ep: warmup_cosine(ep, args.epochs, ORIGINAL["warmup_epochs"], ORIGINAL["min_lr_ratio"]))
        if original else (lambda ep: 1.0))
    ema = EMA(model, ORIGINAL["ema_decay"]) if original else None
    eval_model = copy.deepcopy(model)
    train_loader = make_loaders(split, batch_size=args.batch_size, seed=args.seed)[0]

    best, best_epoch, best_state, history, started = -1.0, 0, None, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for b in train_loader:
            b = b.to(device)
            logits = model(b.x, b.edge_index, b.edge_attr, edge_type=b.edge_type, x_seq=b.x_seq, seq_mask=b.seq_mask, **({"dt_seq": b.dt_seq} if getattr(model,"time_aware_dt",False) else {}))
            loss = criterion(logits, b.y)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            if ema is not None:
                ema.update(model)
            total, seen = total + loss.item() * b.y.numel(), seen + b.y.numel()
        schedule.step()
        eval_model.load_state_dict(ema.shadow if ema is not None else model.state_dict())
        y, prob = predict(eval_model, split.val, device)
        val_f1 = macro_f1(y, prob.argmax(1), len(names))[0]
        history.append({"epoch": epoch, "loss": total / seen, "val_macro_f1": val_f1})
        if val_f1 > best:
            best, best_epoch, best_state = val_f1, epoch, copy.deepcopy(eval_model.state_dict())
        if not args.quiet:
            print(f"epoch {epoch:3d} loss {total / seen:.4f} val {val_f1:.4f} best {best:.4f}@{best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    training_seconds = time.time() - started
    training_seconds=time.time()-started
    model.load_state_dict(best_state)

    y_val, p_val = predict(model, split.val, device)
    normal_scores = 1.0 - p_val[y_val == normal, normal]
    threshold = float(torch.quantile(normal_scores, 1.0 - args.target_far)) if normal_scores.numel() else None
    def evaluate(graphs, tag, predictions=None):
        y, p = predictions if predictions is not None else predict(model, graphs, device)
        path = Path(args.out) / f"predictions_{tag}.npz" if args.out and args.save_predictions else None
        return audited_score(graphs, y, p, names, normal, threshold, path)

    result = {
        "commit": git_commit(), "model": args.arch, "dataset": pool.dataset, "mode": split.meta["mode"],
        "level": split.meta["level"], "fold": split.meta["fold"], "n_folds": split.meta["n_folds"],
        "split_fingerprint": split.meta["split_fingerprint"], "optimizer_seed": args.seed,
        "settings": {k: v for k, v in vars(args).items() if k not in ("out", "quiet")},
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None,
        "training_seconds": training_seconds, "training_seconds": training_seconds, "best_epoch": best_epoch, "epochs_run": len(history), "seconds": round(time.time() - started, 1),
        "alarm_threshold_from_validation": threshold, "test_relations_changed": edges_changed,
        "val": evaluate(split.val, "val", (y_val, p_val)),
        "test": evaluate(split.test, "test"),
        "extra": {group: evaluate(graphs, f"extra_{group}")
                  for group, graphs in split.extra.items()},
        "counts": split.meta["counts"], "warnings": split.meta["warnings"], "history": history,
    }
    result["test_by_group"] = {
        group: evaluate([g for g in split.test if g.group == group], f"group_{group}")
        for group in sorted({g.group for g in split.test})
    }
    if split.meta["level"] == 3:  # same stretch of time as the temporal task's test part
        late = late_slice(split.test, pool)
        result["test_late_slice"] = evaluate(late, "late")
    result["provenance"] = provenance(args.pool, split, pool.feature_names, args.out)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        torch.save(best_state, out / "best.pt")
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", required=True)
    ap.add_argument("--clean-select", action="store_true")
    ap.add_argument("--mask-isolated", action="store_true")
    ap.add_argument("--residual-mode", choices=["gated","add","concat"], default="gated")
    ap.add_argument("--nbr-current-only", action="store_true")
    ap.add_argument("--time-aware-dt", action="store_true")
    ap.add_argument("--gnn-layers", type=int, choices=[1,2], default=2)
    ap.add_argument("--loss-mode", choices=["coupled","decoupled"], default="coupled")
    ap.add_argument("--val-group", default=None)
    ap.add_argument("--source-matched-temporal", action="store_true")
    ap.add_argument("--drop-feature", action="append", default=[])
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--mode", required=True, choices=["random", "temporal", "topology"])
    ap.add_argument("--fold", type=int, default=0, help="held-out group for --mode topology")
    ap.add_argument("--seed", type=int, default=42, help="optimizer seed")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--arch", default="local_deviation", choices=ARCHS)
    ap.add_argument("--edge-scope", default="factual_1hop", choices=["factual_1hop", "self_only"],
                    help="self_only hides neighbours from a graph model")
    ap.add_argument("--history", type=int, default=64, help="past windows per node, current one included")
    ap.add_argument("--temporal", default="ssm", choices=["ssm", "gru", "none"])
    ap.add_argument("--relational", default="deviation", choices=["deviation", "concat", "none"])
    ap.add_argument("--no-absolute", action="store_true", help="feed deviations only")
    ap.add_argument("--no-deviation", action="store_true", help="feed absolute values only")
    ap.add_argument("--no-count", action="store_true", help="drop the degree-scaled channel")
    ap.add_argument("--edges", default="true", choices=["true", "rewired", "permuted"],
                    help="rewired: each window's relations become a random graph with the same degrees; "
                         "permuted: the same structure on randomly relabelled nodes")
    ap.add_argument("--recipe", default="original", choices=["original", "simple"],
                    help="original: the earlier DirectionalGate recipe (class-balanced focal loss, warm-up and "
                         "cosine decay, EMA weights, batch 32); it overrides --batch-size, --lr and --weight-decay. "
                         "simple: weighted cross-entropy at a constant learning rate")
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-class-weight", type=float, default=10.0)
    ap.add_argument("--target-far", type=float, default=0.05)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="directory for metrics.json and best.pt")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main() -> None:
    result = run(parser().parse_args())
    print(json.dumps({k: result[k] for k in ("model", "dataset", "mode", "fold", "split_fingerprint", "best_epoch")}
                     | {"val_macro_f1": result["val"]["macro_f1"], "test_macro_f1": result["test"]["macro_f1"]}))


if __name__ == "__main__":
    main()
