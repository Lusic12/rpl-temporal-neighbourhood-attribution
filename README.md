# RPL Temporal–Neighbourhood Attribution

**Project Page:** https://lusic12.github.io/rpl-temporal-neighbourhood-attribution/

This folder contains the code used to study current node state (`C`), own history (`H`), and one-hop neighbourhood information (`N`) under held-out RPL network groups. It is a self-contained **code folder**: copy its contents to the root of a new repository or archive it as supplementary code. Raw datasets, generated pools, model weights, predictions, and server paths are excluded.

The evaluated target is one node in one time window. The main RPL-IDS-Beh representation uses causal per-window counter deltas. RADAR and UOS-IOTSH retain their documented primary representations. The code includes tree features, graph baselines, LocalDeviationNet, held-out and source-matched temporal splits, rewiring controls, frozen evaluation, and gateway profiling.

## Original datasets and citations

Download the original archives from their creators; this repository does not redistribute them. If you use this benchmark, cite the original dataset publications as well as this study:

| Dataset | Original publication | Original data |
|---|---|---|
| RADAR | [Agiollo et al., *DETONAR* (2021)](https://doi.org/10.1109/TNSM.2021.3075496) | [RADAR project and download](https://spritz.math.unipd.it/projects/detonar/) |
| RPL-IDS-Beh | [Nassrullah and Alisa (2025)](https://doi.org/10.22266/ijies2025.0630.11) | [Source repository, pinned commit `52d92963`](https://github.com/HUNSR/RPL-IDS-Behavior-Dataset/tree/52d92963ec1d24fdb5fcee2007f75281ceb10b6c) |
| UOS-IOTSH | [Alchikh Omar et al. (2024)](https://doi.org/10.1016/j.dib.2024.110650) | [Dataset record](https://doi.org/10.5281/zenodo.11276107); [source repository, pinned commit `d9f940f`](https://github.com/UOSIOTSH2024/UOS_IOTSH_2024-Dataset/tree/d9f940f59882955a6ee743cd48d1c131c569b957) |

The exact archive checksums, raw-to-pool commands, and held-out split checks are in [docs/DATA.md](docs/DATA.md).

## Install

Use Python 3.11. Create and activate a virtual environment, then install the PyTorch build appropriate for your CPU/CUDA platform using the [official PyTorch selector](https://pytorch.org/get-started/locally/). Finish with:

```bash
python -m venv .venv
source .venv/bin/activate
# Install PyTorch here using the official CPU/CUDA command for this machine.
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -t . -q
```

The recorded server environment used Python 3.11.17, PyTorch 2.6.0+cu124, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, XGBoost 3.2.0, pandas 2.2.3, LightGBM 4.6.0, and psutil 6.1.1. `requirements.txt` gives compatible ranges; it is not a byte-for-byte environment lock. `torch_geometric` is needed only for the optional `make_loaders(..., pyg=True)` adapter, not the training commands below.

## Prepare data

Follow [docs/DATA.md](docs/DATA.md) to download the pinned public archives, verify their hashes, build three graph pools, and derive the causal delta pool. The run manifest expects these filenames in `data/pools/`:

| File | Use |
|---|---|
| `radar.pt` | RADAR primary |
| `beh_cum.pt` | RPL-IDS-Beh released cumulative counters; diagnostic |
| `beh_delta.pt` | RPL-IDS-Beh causal per-window deltas; primary |
| `uos.pt` | UOS-IOTSH primary; drop `interval_mean` in model commands |
| `radar_preonset_filtered.pt` | RADAR sensitivity only |

No dataset is bundled. Pool serialization hashes may differ after rebuilding; verify graph keys, labels, features, edges, and split membership rather than inferring equivalence from a model score.

**Building a pool and splitting it are separate steps.** `iotj_data.build_pools` reconstructs the graph dataset from raw files; `scripts/build_revision_pools.py` derives Beh deltas. `iotj_data.splits.assign` and `iotj_data.make_split` then produce deterministic train/validation/test assignments when a run starts. `make_split` fits Yeo-Johnson and z-score preprocessing on the training targets of that fold only. Merely downloading the raw files and calling the split function does not create the server's graph pool.

After building, check graph/target counts and all 25 held-out split fingerprints against saved server results:

```bash
python scripts/check_protocol.py --out results/protocol_check.json
```

This verifies split membership, not every feature, label and edge. For full content parity, run `iotj_data.verify_pool` against an archived reference pool as described in [docs/DATA.md](docs/DATA.md).

## Reproducing reported performance

The main held-out folds are **fixed**, not drawn again on each run. RADAR and RPL-IDS-Beh rotate sorted layout/source-topology groups; UOS-IOTSH chooses whole validation captures by a deterministic, stratified shuffle with split seed 42. Check `split_fingerprint` before comparing scores. The reported results aggregate optimiser seeds 42, 43, and 44 within each group.

Scores vary across the three optimiser seeds because model initialisation and training differ. Even with the same seed, exact Macro-F1 may change across library versions, CPU/GPU numerical backends, or nondeterministic kernels. A different raw archive, reconstruction rule, group mapping, or split fingerprint represents a different evaluation input or protocol; its score should not be presented as a direct reproduction. Matching the split fingerprint alone does not prove that features, labels, and edges match the archived pool.

## Check one split and run one model

```bash
python -m iotj_data.report data/pools/beh_delta.pt
python -m rpl_shift.baselines \
  --pool data/pools/beh_delta.pt --mode topology --fold 0 --split-seed 42 --seed 42 \
  --model xgboost --lags 8 --neighbours --eval-metric mlogloss \
  --device cpu --save-predictions --out results/example_xgb_chn
python -m rpl_shift.train \
  --pool data/pools/beh_delta.pt --mode topology --fold 0 --split-seed 42 --seed 42 \
  --arch local_deviation --history 8 --relational deviation \
  --device cpu --save-predictions --out results/example_ldn
```

These are smoke examples. For exact reported cells, use the locked arguments in `configs/experiment_jobs.jsonl` and verify the split fingerprint in each `metrics.json`.

## Replay recorded revision jobs

`configs/experiment_jobs.jsonl` contains **683** portable job definitions from the three completed revision batches: Table 7 extras, temporal/compact controls, and RADAR pre-onset sensitivity. It stores the original module hash, pool hash, split fingerprint when recorded, fold, seed, and complete CLI flags. It does not contain model weights or measurements. The base paper runs predating these batches are not part of this manifest.

```bash
python scripts/run_jobs.py --stage v12_table7                 # preview count and example IDs
python scripts/run_jobs.py --match b_xgb_chn_rewired_delta --max-jobs 1 --execute
python scripts/run_jobs.py --stage v13_temporal_compact --execute
```

The runner skips a completed `metrics.json` only when its split fingerprint matches. It writes a log and portable `release_job.json` beside each run. Use `--device cpu` or `--device cuda` only if you intentionally change the recorded backend; resource measurements are hardware dependent. `--require-source-pool-hash` requires byte-identical archived pools and is stricter than semantic raw-to-pool equivalence.

## Evaluate and profile a saved run

```bash
python -m rpl_shift.eval_frozen --run results/example_xgb_chn \
  --pool-root data/pools --out results/example_xgb_chn/frozen.json
python -m rpl_shift.profile_gateway --run results/example_xgb_chn \
  --pool-root data/pools --out results/example_xgb_chn/profile.json
```

The profile command measures the local machine; it does not reproduce server latency by itself. See [docs/PROVENANCE.md](docs/PROVENANCE.md) for the two code versions used by the archived jobs and the limits of this release.

## Layout

```text
iotj_data/      raw-to-pool builder, graph pool, causal history, splits and scaling
rpl_shift/      tree/graph/LDN models, train, frozen evaluation and profiling
scripts/        delta/pre-onset pool builders and portable run replay
configs/        recorded job matrix, split fingerprints and RADAR metadata
tests/          synthetic protocol and model checks
docs/           data acquisition, provenance and release scope
```

The `configs/radar_truncated_ids_manifest.csv` mappings were inferred from an audited reference pool and do not independently establish physical node identities. Use them only for the explicitly declared conditional reproduction protocol.

The repository name follows the paper's British spelling, **neighbourhood**. The Python module name `rpl_shift` is retained so recorded commands and checkpoints continue to resolve.
