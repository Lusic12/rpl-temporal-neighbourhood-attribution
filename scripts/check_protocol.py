"""Check rebuilt pool sizes and recorded held-out split memberships.

This checks graph counts and split fingerprints. It does not replace a
raw-to-pool feature/label/edge parity check against an archived reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from iotj_data.pool import Pool
from iotj_data.splits import PARTS, assign


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs/protocol_reference.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path: Path, reference: dict, seed: int, require_file_hash: bool) -> dict:
    pool = Pool.load(path)
    pool.check()
    failures = []
    for label, actual, expected in (
        ("dataset", pool.dataset, reference["dataset"]),
        ("graphs", pool.num_graphs, reference["graphs"]),
        ("targets", pool.num_nodes, reference["targets"]),
        ("features", len(pool.feature_names), reference["features"]),
        ("classes", len(pool.class_names), reference["classes"]),
    ):
        if actual != expected:
            failures.append(f"{label}: got {actual!r}, expected {expected!r}")
    if require_file_hash:
        digest = sha256(path)
        if digest != reference["archived_pool_sha256"]:
            failures.append(f"file SHA-256: got {digest}, expected {reference['archived_pool_sha256']}")
    columns = pool.index_columns()
    sizes = pool.graph_sizes()
    folds = {}
    for fold, expected in sorted(reference["folds"].items(), key=lambda item: int(item[0])):
        assigned, _ = assign(**columns, level=3, fold=int(fold), seed=seed,
                             level3=pool.level3, sizes=sizes,
                             cut_by=pool.split_defaults.get("cut_by", "windows"))
        digest = hashlib.sha256()
        for part in PARTS:
            for index, label in enumerate(assigned):
                if label == part:
                    digest.update(f"{part}|{columns['runs'][index]}|{columns['windows'][index]}\n".encode())
        actual = digest.hexdigest()[:12]
        folds[fold] = actual
        if actual != expected:
            failures.append(f"fold {fold}: got {actual}, expected {expected}")
    return {"pool": str(path), "pass": not failures, "graphs": pool.num_graphs,
            "targets": pool.num_nodes, "split_fingerprints": folds,
            "failures": failures,
            "scope": "counts and membership; not raw feature/label/edge parity"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", type=Path, help="Pool path; repeat to check several")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--require-file-hash", action="store_true", help="Require byte-identical archived .pt")
    parser.add_argument("--out", type=Path, help="Write the check report as JSON")
    args = parser.parse_args()
    expected = json.loads(args.reference.read_text())
    paths = args.pool or [ROOT / "data/pools" / name for name in expected["pools"]]
    results = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Pool missing: {path}")
        item = expected["pools"].get(path.name)
        if item is None:
            parser.error(f"No reference for pool name {path.name!r}")
        results.append(check(path, item, expected["split_seed"], args.require_file_hash))
    report = {"pass": all(item["pass"] for item in results), "results": results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
