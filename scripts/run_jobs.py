"""Preview or replay the recorded revision jobs with portable pool/output paths.

Run from any directory; all paths in the manifest are relative to this release.
The default is a preview. Add --execute to start training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/experiment_jobs.jsonl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="append", choices=["v12_table7", "v13_temporal_compact", "v15_radar_preonset"])
    parser.add_argument("--match", help="Run ID substring, for example 'b_xgb_chn_rewired_delta'")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Override the recorded device")
    parser.add_argument("--max-jobs", type=int, help="Limit selected jobs, useful for a smoke run")
    parser.add_argument("--require-source-pool-hash", action="store_true", help="Require byte-identical archived pool")
    parser.add_argument("--execute", action="store_true", help="Start the selected training jobs")
    args = parser.parse_args()

    jobs = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    if args.stage:
        jobs = [job for job in jobs if job["id"].split("/")[0] in args.stage]
    if args.match:
        jobs = [job for job in jobs if args.match in job["id"]]
    if args.max_jobs is not None:
        if args.max_jobs < 1:
            parser.error("--max-jobs must be positive")
        jobs = jobs[: args.max_jobs]
    if not jobs:
        parser.error("No jobs match the selection")

    print(f"Selected {len(jobs)} jobs; mode: {'execute' if args.execute else 'preview'}", flush=True)
    if not args.execute:
        for job in jobs[:10]:
            print(job["id"])
        if len(jobs) > 10:
            print(f"... and {len(jobs) - 10} more")
        return

    pool_hashes: dict[Path, str] = {}
    for index, job in enumerate(jobs, start=1):
        command = [sys.executable, "-m", job["module"], *job["args"]]
        pool_arg = command.index("--pool") + 1
        out_arg = command.index("--out") + 1
        pool = ROOT / command[pool_arg]
        out = ROOT / command[out_arg]
        if not pool.is_file():
            raise FileNotFoundError(f"Missing pool for {job['id']}: {pool}")
        if args.require_source_pool_hash:
            if pool not in pool_hashes:
                pool_hashes[pool] = sha256(pool)
            digest = pool_hashes[pool]
            if digest != job["source_pool_sha256"]:
                raise ValueError(f"Pool SHA-256 differs for {job['id']}: {digest}")
        if args.device:
            if "--device" in command:
                command[command.index("--device") + 1] = args.device
            else:
                command += ["--device", args.device]
        metrics = out / "metrics.json"
        if metrics.is_file():
            existing = json.loads(metrics.read_text())
            expected = job.get("split_fingerprint")
            if expected and existing.get("split_fingerprint") != expected:
                raise ValueError(f"Existing split fingerprint differs for {job['id']}")
            print(f"[{index}/{len(jobs)}] already complete: {job['id']}", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "release_job.json").write_text(json.dumps(job, indent=2) + "\n")
        print(f"[{index}/{len(jobs)}] {job['id']}", flush=True)
        with (out / "train.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            raise RuntimeError(f"Training failed for {job['id']}; see {out / 'train.log'}")
        if not metrics.is_file():
            raise RuntimeError(f"No metrics.json after {job['id']}")
        result = json.loads(metrics.read_text())
        expected = job.get("split_fingerprint")
        if expected and result.get("split_fingerprint") != expected:
            raise ValueError(f"Split fingerprint differs after {job['id']}")
    print(f"Finished {len(jobs)} selected jobs", flush=True)


if __name__ == "__main__":
    main()
