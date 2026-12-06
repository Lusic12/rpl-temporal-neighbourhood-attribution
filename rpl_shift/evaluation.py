"""Auditable evaluation artifacts for the November inductive revision."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def drop_features(pool, names):
    missing = set(names) - set(pool.feature_names)
    if missing:
        raise ValueError(f"Unknown features: {sorted(missing)}")
    keep = [i for i, name in enumerate(pool.feature_names) if name not in names]
    if not keep:
        raise ValueError("Cannot remove all features")
    pool.x = pool.x[:, keep]
    pool.feature_names = [pool.feature_names[i] for i in keep]
    return pool


def evaluate(graphs, y, prob, names, normal, threshold, path=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from .train import score
    result = score(y, prob, names, normal, threshold)
    from .calibration import probability_metrics
    result.update(probability_metrics(y.numpy(),prob.numpy()))
    ids = [f"{g.run}|{g.window}|{node}" for g in graphs for node in g.node_ids.tolist()]
    assert len(ids) == len(y) == len(prob)
    assert len(ids) == len(set(ids)), "Duplicate target IDs"
    assert torch.equal(y, torch.cat([g.y for g in graphs]))
    result["target_fingerprint"] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    attack = (y != normal).numpy()
    s = (1 - prob[:, normal]).numpy()
    result["attack_prevalence"] = float(attack.mean())
    p = prob.detach().double().clamp_min(1e-12)
    p = p / p.sum(1,keepdim=True)
    result["nll"] = float(-p[torch.arange(len(y)), y].log().mean())
    result["brier_multiclass"] = float(((p-torch.nn.functional.one_hot(y,len(names)))**2).sum(1).mean())
    confidence,predicted=p.max(1);correct=predicted.eq(y).double();ece=0.
    for i in range(15):
        selected=(confidence>=i/15)&((confidence<(i+1)/15) if i<14 else (confidence<=1))
        if selected.any():ece+=float(selected.double().mean()*(confidence[selected].mean()-correct[selected].mean()).abs())
    result["ece_15_equal_width"] = ece
    result["confusion_matrix_true_rows_pred_columns"] = torch.bincount(y*len(names)+predicted,minlength=len(names)**2).reshape(len(names),len(names)).tolist()
    result["attack_ap"] = float(average_precision_score(attack, s)) if attack.any() else None
    result["attack_auroc"] = float(roc_auc_score(attack, s)) if len(set(attack)) == 2 else None
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, y=y.numpy(), prob=prob.numpy(), target_ids=np.asarray(ids),
                            class_names=np.asarray(names))
    return result


def provenance(pool_path, split, feature_names, out=None):
    root = Path(__file__).resolve().parents[1]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for directory in ("iotj_data", "rpl_shift") for p in sorted((root / directory).rglob("*.py"))}
    info = {"pool_sha256": hashlib.sha256(Path(pool_path).read_bytes()).hexdigest(),
            "feature_names": feature_names, "source_sha256": hashes,
            "split_info": split.meta["split_info"], "scaler_state":split.scaler.state_dict()}
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "scaler_state.json").write_text(json.dumps(split.scaler.state_dict(), indent=2)+"\n")
        (Path(out) / "split_manifest.json").write_text(json.dumps(split.manifest(), indent=2) + "\n")
    return info
