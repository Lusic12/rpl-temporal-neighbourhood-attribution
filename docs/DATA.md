# Data acquisition and pool construction

Obtain the **pinned** releases used in the experiments from the dataset owners:

| Dataset | Source | Required file SHA-256 |
|---|---|---|
| RADAR | [DETONAR/RADAR project](https://spritz.math.unipd.it/projects/detonar/) | `8e409f63b81c380fde8382576db04d6abbe336e8f94000cc1bb7db6f5891f897` for the ZIP |
| RPL-IDS-Beh | [source repository at commit `52d92963`](https://github.com/HUNSR/RPL-IDS-Behavior-Dataset/tree/52d92963ec1d24fdb5fcee2007f75281ceb10b6c) | `99a21dda43aa66392951f3add11c8ff695254f806f4ec5185758f6f706e8c458` for `RPL-IDS-Beh.csv` |
| UOS-IOTSH | [source repository at commit `d9f940f`](https://github.com/UOSIOTSH2024/UOS_IOTSH_2024-Dataset/tree/d9f940f59882955a6ee743cd48d1c131c569b957) | `44460eb53931174909b82feb1d6d37b38cb0ef3514a84eb6907d0342ef064d63` for the RAR |

When reporting results, cite the original publications: [RADAR / DETONAR](https://doi.org/10.1109/TNSM.2021.3075496), [RPL-IDS-Beh](https://doi.org/10.22266/ijies2025.0630.11), and [UOS-IOTSH](https://doi.org/10.1016/j.dib.2024.110650). The UOS-IOTSH dataset also has a [separate Zenodo record](https://doi.org/10.5281/zenodo.11276107).

Verify the **archive bytes** before extraction. A source site may wrap an archive in a confirmation page, and a matching filename is insufficient. The source repositories must be credited in any redistributed study; the original datasets are not bundled here.

The RADAR extracted root contains scenario folders with `Packet_Trace_1500s/*.csv`; the UOS root contains its capture CSV tree. For RPL-IDS-Beh, extract the same pinned repository and pass `python-analysis/dataset` as the topology log root. The builder requires these logs to recover six source topology groups; the CSV alone is insufficient for that grouping.

**Do not reuse a legacy five-fold Beh pool grouped by simulation run.** It can have the same 7,030 graphs and 158,254 targets while assigning different held-out groups. The journal protocol requires the six source topologies recovered from the pinned logs; `scripts/check_protocol.py` will detect a wrong fold structure or split fingerprint.

From the code folder, run (replace placeholder paths with your verified downloads):

```bash
python -m iotj_data.build_pools --dataset beh \
  --source /path/to/RPL-IDS-Beh.csv \
  --beh-log-root /path/to/pinned-beh-repo/python-analysis/dataset \
  --out data/pools/beh_cum.pt

python scripts/build_revision_pools.py \
  --beh-in data/pools/beh_cum.pt --beh-out data/pools/beh_delta.pt

python -m iotj_data.build_pools --dataset radar \
  --source /path/to/radar-scenario-root --source-archive /path/to/radar.zip \
  --radar-truncated legacy_manifest \
  --radar-manifest configs/radar_truncated_ids_manifest.csv \
  --out data/pools/radar.pt

python -m iotj_data.build_pools --dataset uos \
  --source /path/to/uos-capture-root --source-archive /path/to/uos.rar \
  --out data/pools/uos.pt

python scripts/build_preonset_pool.py

python scripts/check_protocol.py --out results/protocol_check.json
```

The five `*.pt` files above are **graph pools**, not train/test splits. The default held-out split is generated when `make_split(pool, mode="topology", fold=f, seed=42)` is called. It selects whole RADAR layout IDs (5 folds), Beh source topologies (6 folds), or UOS layouts (3 folds); `make_split` fits its scaler on train targets only and constructs causal history. `scripts/check_protocol.py` compares graph/target counts and fold fingerprints with `configs/protocol_reference.json`, which was extracted from saved server metrics and job manifests. Matching these fingerprints confirms sample membership, not exact feature/label/edge content.

To export full graph-key memberships for inspection without fitting a model, run:

```bash
python -m iotj_data.export_reproduction_manifest \
  --pools data/pools/radar.pt data/pools/uos.pt \
  --out results/reconstruction_manifest_other --split-seed 42
python -m iotj_data.export_reproduction_manifest \
  --pools data/pools/beh_cum.pt \
  --out results/reconstruction_manifest_beh_cum --split-seed 42
python -m iotj_data.export_reproduction_manifest \
  --pools data/pools/beh_delta.pt \
  --out results/reconstruction_manifest_beh_delta --split-seed 42
```

The export module names its output subfolder by dataset; `beh_cum.pt` and `beh_delta.pt` both have dataset name `rpl_ids_beh`, so they require separate invocations as shown.

`beh_delta.pt` is derived causally within each `(run,node)` sequence: recover integer counts from `log1p`, take adjacent differences, set the first observation and negative reset differences to zero, then apply `log1p`. The transform applies only to `dis_sent`, `dio_sent`, and `dao_sent`. `radar_preonset_filtered.pt` removes wholly pre-onset windows in five fixed early-label families and is **only** a sensitivity pool.

`build_pools.py` records the source hashes and graph inventory in `*.build.json`. `build_revision_pools.py` and `build_preonset_pool.py` also write audit JSON. Use `python -m iotj_data.report data/pools/*.pt` to inspect fold membership. If an archived reference pool is available, `python -m iotj_data.verify_pool --reference /path/to/reference.pt --built data/pools/radar.pt --atol 1e-4 --rtol 1e-6 --out results/radar_parity.json` compares graph keys, labels, directed-edge multisets, and features. The reference is a validation aid, not an input to `build_pools.py`.

RADAR's seven conditional truncated-token mappings in `configs/radar_truncated_ids_manifest.csv` came from comparison with a reference pool. That mapping supports reproducing this benchmark representation; it does not verify the underlying physical identity of those tokens. The alternative `--radar-truncated exclude` builds a different pool and should not be used to claim the recorded scores.
