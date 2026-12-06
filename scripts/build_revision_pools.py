#!/usr/bin/env python3
"""Build sensitivity pools directly from released .pt pools without reading labels or splits.

1. RPL-IDS-Beh causal counter increments (--beh-in -> --beh-out):
   Recovers integer counters via expm1, computes causal same-(run, node) first
   differences, clamps first observation and negative resets/wraps to 0, and
   re-encodes with log1p.

2. RADAR version forward-fill + mask (--radar-in -> --radar-out):
   Within each (run, node_id) ordered by window, replaces version_mean == 0 with
   the most recent positive version_mean (leading zeros remain 0) and appends a
   binary version_observed indicator column (1 where version_mean > 0, else 0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from iotj_data import Pool


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_beh_increments(pool: Pool, source_sha: str) -> dict:
    names = ["dis_sent", "dio_sent", "dao_sent"]
    indices = [pool.feature_names.index(n) for n in names]
    gi = pool.graph_of_node().numpy()
    run = pool.run_idx.numpy()[gi]
    node = pool.node_ids.numpy()
    window = pool.window.numpy()[gi]
    order = np.lexsort((window, node, run))
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = (run[order][1:] != run[order][:-1]) | (node[order][1:] != node[order][:-1])
    w = window[order]
    assert np.all(starts[1:] | (w[1:] > w[:-1]))

    x = pool.x.numpy().copy()
    values = np.expm1(x[:, indices].astype(np.float64))
    rounded = np.rint(values)
    err = float(np.max(np.abs(values - rounded)))
    if err > 0.01 or (rounded < 0).any():
        raise ValueError(f"Unexpected counter recovery error {err}")
    ordered = rounded[order]
    delta = np.zeros_like(ordered)
    delta[1:] = ordered[1:] - ordered[:-1]
    delta[starts] = 0
    decreases = delta < 0
    delta[decreases] = 0
    x[order[:, None], np.asarray(indices)[None, :]] = np.log1p(delta).astype(np.float32)
    pool.x = torch.from_numpy(x)

    report = {
        "source_pool_sha256": source_sha,
        "counter_columns": names,
        "initial_observations_zero": int(starts.sum()),
        "negative_transitions": {k: int(decreases[:, i].sum()) for i, k in enumerate(names)},
        "reconstruction_max_integer_abs_error": err,
        "rule": "expm1(log1p count), nearest integer, causal same-run/node difference; first and negative differences set zero",
    }
    pool.provenance = {**pool.provenance, "increment_sensitivity": report}
    return report


def build_radar_version_ffill(pool: Pool, source_sha: str) -> dict:
    ver_col = "version_mean_source_packets" if "version_mean_source_packets" in pool.feature_names else "version_mean"
    vi = pool.feature_names.index(ver_col)
    gi = pool.graph_of_node().numpy()
    run = pool.run_idx.numpy()[gi]
    node = pool.node_ids.numpy()
    window = pool.window.numpy()[gi]
    order = np.lexsort((window, node, run))
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = (run[order][1:] != run[order][:-1]) | (node[order][1:] != node[order][:-1])

    x = pool.x.numpy().copy()
    orig = x[:, vi]
    obs = (orig > 0.0).astype(np.float32)
    filled = orig[order].copy()
    last = 0.0
    n_ffilled = 0
    for k in range(len(filled)):
        if starts[k]:
            last = 0.0
        if filled[k] > 0.0:
            last = float(filled[k])
        elif last > 0.0:
            filled[k] = last
            n_ffilled += 1
    x[order, vi] = filled
    x_new = np.concatenate([x, obs[:, None]], axis=1).astype(np.float32)
    pool.x = torch.from_numpy(x_new)
    pool.feature_names = list(pool.feature_names) + ["version_observed"]

    report = {
        "source_pool_sha256": source_sha,
        "version_column": ver_col,
        "total_targets": int(len(orig)),
        "observed_positive_count": int(obs.sum()),
        "zero_before_ffill": int((orig == 0.0).sum()),
        "forward_filled_count": int(n_ffilled),
        "remaining_zero_after_ffill": int((x[:, vi] == 0.0).sum()),
        "appended_feature": "version_observed",
    }
    pool.provenance = {**pool.provenance, "version_ffill_sensitivity": report}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--beh-in", type=Path, default=None)
    ap.add_argument("--beh-out", type=Path, default=None)
    ap.add_argument("--radar-in", type=Path, default=None)
    ap.add_argument("--radar-out", type=Path, default=None)
    args = ap.parse_args()

    if not ((args.beh_in and args.beh_out) or (args.radar_in and args.radar_out)):
        ap.error("Specify at least one (--beh-in/--beh-out) or (--radar-in/--radar-out) pair")

    if args.beh_in and args.beh_out:
        digest = sha256(args.beh_in)
        pool = Pool.load(args.beh_in)
        rep = build_beh_increments(pool, digest)
        args.beh_out.parent.mkdir(parents=True, exist_ok=True)
        pool.save(args.beh_out)
        rep["output_sha256"] = sha256(args.beh_out)
        args.beh_out.with_suffix(".audit.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({"built": str(args.beh_out), **rep}))

    if args.radar_in and args.radar_out:
        digest = sha256(args.radar_in)
        pool = Pool.load(args.radar_in)
        rep = build_radar_version_ffill(pool, digest)
        args.radar_out.parent.mkdir(parents=True, exist_ok=True)
        pool.save(args.radar_out)
        rep["output_sha256"] = sha256(args.radar_out)
        args.radar_out.with_suffix(".audit.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({"built": str(args.radar_out), **rep}))


if __name__ == "__main__":
    main()
