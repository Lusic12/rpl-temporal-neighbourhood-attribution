"""Export pool metadata and exact split memberships, without fitting a model/scaler.

Run on the data server: python -m iotj_data.export_reproduction_manifest
    --pools data/pools/radar.pt data/pools/rpl_ids_beh.pt data/pools/uos.pt
    data/pools/rout04.pt --out reports/reproduction_manifest --split-seed 42
The output describes existing pools; it does not reconstruct them from raw data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import torch

from iotj_data.pool import Pool
from iotj_data.splits import PARTS, assign


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export(path: Path, output: Path, seed: int) -> dict:
    pool = Pool.load(path)
    pool.check()
    columns = pool.index_columns()
    sizes = pool.graph_sizes()
    directory = output / pool.dataset
    directory.mkdir()  # refuse accidental overwrite, including duplicate datasets
    with (directory / "graphs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pool_index", "run", "window", "group", "stratum", "extra", "node_targets", "edges"])
        for i in range(pool.num_graphs):
            writer.writerow([i, columns["runs"][i], columns["windows"][i], columns["groups"][i],
                             columns["strata"][i], int(columns["extra"][i]), sizes[i],
                             int(pool.edge_ptr[i + 1] - pool.edge_ptr[i])])
    run_records = []
    for run in pool.runs:
        indices = [i for i, value in enumerate(columns["runs"]) if value == run]
        run_records.append({"run": run, "groups": sorted({columns["groups"][i] for i in indices}),
                            "strata": sorted({columns["strata"][i] for i in indices}),
                            "extra": sorted({columns["extra"][i] for i in indices}),
                            "graphs": len(indices), "node_targets": sum(sizes[i] for i in indices)})
    metadata = {"dataset": pool.dataset, "pool_file": path.name, "pool_sha256": sha256(path),
                "graphs": pool.num_graphs, "node_targets": pool.num_nodes,
                "class_names": pool.class_names, "feature_names": pool.feature_names,
                "edge_dim": pool.edge_dim, "level3": pool.level3,
                "split_defaults": pool.split_defaults, "runs": run_records,
                "provenance": pool.provenance,
                "scope": "Export of existing pool metadata; not an independent raw-data reconstruction."}
    dump(directory / "pool.json", metadata)
    tasks = [(1, 0), (2, 0)]
    if pool.level3:
        folds = (int(pool.level3["n_folds"]) if pool.level3["mode"] == "group" else
                 len({columns["groups"][i] for i in range(pool.num_graphs) if not columns["extra"][i]}))
        tasks += [(3, fold) for fold in range(folds)]
    summaries = []
    for level, fold in tasks:
        parts, info = assign(**columns, level=level, fold=fold, seed=seed,
                             level3=pool.level3, sizes=sizes,
                             cut_by=pool.split_defaults.get("cut_by", "windows"))
        ids, counts = {}, {}
        digest = hashlib.sha256()
        for part in PARTS:
            indices = [i for i, assigned in enumerate(parts) if assigned == part]
            ids[part] = [[columns["runs"][i], columns["windows"][i]] for i in indices]
            for run, window in ids[part]:
                digest.update(f"{part}|{run}|{window}\n".encode("utf-8"))
            support = torch.zeros(len(pool.class_names), dtype=torch.long)
            for i in indices:
                support += torch.bincount(pool.y[int(pool.node_ptr[i]):int(pool.node_ptr[i + 1])],
                                          minlength=len(pool.class_names))
            counts[part] = {"graphs": len(indices), "node_targets": sum(sizes[i] for i in indices),
                            "class_support": dict(zip(pool.class_names, support.tolist()))}
        full_hash = digest.hexdigest()
        result = {"dataset": pool.dataset, "level": level, "fold": fold if level == 3 else None,
                  "requested_split_seed": seed, "split_info": info,
                  "pool_sha256": metadata["pool_sha256"], "split_fingerprint": full_hash[:12],
                  "membership_sha256": full_hash, "counts": counts,
                  "sample_ids_by_split": ids,
                  "extra_sample_ids": [[columns["runs"][i], columns["windows"][i]]
                                       for i in range(pool.num_graphs) if columns["extra"][i]],
                  "scope": "Membership only; does not fingerprint features, labels, history, scaler or model."}
        name = f"level{level}" + (f"_fold{fold}" if level == 3 else "") + ".json"
        dump(directory / name, result)
        summaries.append({k: result[k] for k in ("dataset", "level", "fold", "split_fingerprint", "counts")})
    return {"pool": metadata["pool_file"], "sha256": metadata["pool_sha256"], "splits": summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory; must not exist")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    versions = {}
    for name in ("torch", "numpy", "pandas", "scipy", "scikit-learn", "torch-geometric", "xgboost"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    dump(args.out / "environment.json", {"python": platform.python_version(), "platform": platform.platform(),
                                        "packages": versions, "scope": "Manifest export environment, not necessarily original training environment"})
    summary = [export(path, args.out, args.split_seed) for path in args.pools]
    dump(args.out / "summary.json", summary)
    hashes = {path.relative_to(args.out).as_posix(): sha256(path)
              for path in sorted(args.out.rglob("*")) if path.is_file()}
    dump(args.out / "checksums.json", hashes)
    print(json.dumps({"out": str(args.out), "datasets": len(summary),
                      "splits": sum(len(item["splits"]) for item in summary)}))


if __name__ == "__main__":
    main()
