"""Recreate the RADAR pre-onset sensitivity pool from a RADAR pool and onset metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from iotj_data import Pool


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "data/pools/radar.pt")
    parser.add_argument("--onsets", type=Path, default=root / "configs/radar_early_family_onsets.json")
    parser.add_argument("--out", type=Path, default=root / "data/pools/radar_preonset_filtered.pt")
    args = parser.parse_args()

    pool = Pool.load(args.source)
    config = json.loads(args.onsets.read_text())
    onsets = {run: float(value) for run, value in config["onset_seconds"].items()}
    if len(onsets) != 25:
        raise ValueError("Expected onset metadata for 25 RADAR traces")
    removed = {"graphs": 0, "targets": 0, "positive_targets": 0, "edges": 0}
    retained = []
    keys = []
    for graph_index in range(pool.num_graphs):
        run = pool.run_of(graph_index)
        window = int(pool.window[graph_index])
        node_start, node_end = map(int, (pool.node_ptr[graph_index], pool.node_ptr[graph_index + 1]))
        edge_start, edge_end = map(int, (pool.edge_ptr[graph_index], pool.edge_ptr[graph_index + 1]))
        if run in onsets and (window + 1) * 5 <= onsets[run]:
            removed["graphs"] += 1
            removed["targets"] += node_end - node_start
            removed["positive_targets"] += int((pool.y[node_start:node_end] > 0).sum())
            removed["edges"] += edge_end - edge_start
            continue
        keys.append((run, window))
        retained.append({
            "run": run,
            "window": window,
            "group": pool.group_of(graph_index),
            "stratum": pool.strata[int(pool.stratum_idx[graph_index])],
            "extra": bool(pool.extra[graph_index]),
            "x": pool.x[node_start:node_end],
            "y": pool.y[node_start:node_end],
            "node_ids": pool.node_ids[node_start:node_end],
            "edge_index": pool.edge_index[:, edge_start:edge_end],
            "edge_type": pool.edge_type[edge_start:edge_end],
        })
    expected = {"graphs": 2987, "targets": 56679, "positive_targets": 17469}
    if any(removed[key] != value for key, value in expected.items()):
        raise ValueError(f"Removal counts differ from the published sensitivity: {removed}")
    provenance = dict(pool.provenance)
    provenance["preonset_sensitivity"] = {
        "rule": "For five early-label families, remove graph window when (window+1)*5 seconds <= metadata onset; retain straddling windows",
        "families": config["families"],
        "source_pool_sha256": sha256(args.source),
        "source_audit_sha256": config["source_audit_sha256"],
        "removed": removed,
        "scope": "sensitivity analysis only",
    }
    filtered = Pool.from_graphs(pool.dataset, retained, class_names=pool.class_names,
                               feature_names=pool.feature_names, edge_dim=pool.edge_dim,
                               level3=pool.level3, split_defaults=pool.split_defaults,
                               provenance=provenance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    filtered.save(args.out)
    check = Pool.load(args.out)
    if [(check.run_of(i), int(check.window[i])) for i in range(check.num_graphs)] != keys:
        raise ValueError("Output graph keys differ after serialization")
    report = {"source_pool": str(args.source), "source_sha256": sha256(args.source),
              "onsets_sha256": sha256(args.onsets), "output": str(args.out),
              "output_sha256": sha256(args.out), "removed": removed,
              "retained_graphs": check.num_graphs, "retained_targets": check.num_nodes}
    args.out.with_suffix(".audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
