# Code and experiment provenance

The replay manifest was extracted from saved `job.json` files for 495 v12, 53 v13, and 135 v15 runs. Its 683 entries retain each original source-module SHA-256, pool SHA-256, CLI options, fold, and optimiser seed. Paths to the original private server and Python interpreter were replaced with relative paths; no score was generated or altered for this release.

Most saved jobs ran from the server's `revision_v4_increment_factorial_20261128` source tree:

| Module | SHA-256 in saved jobs |
|---|---|
| `rpl_shift/train.py` | `55fedfa6371fd8cfe1aa5bc7899fdaddaa77b1fc4345128811b6b25f8a6fd659` |
| `rpl_shift/baselines.py` | `42df6a4496fc2ff74bb591cb746223ddc210480ae73829b93c5eaa27e845e968` |
| `iotj_data/build_pools.py` | `8db95f9facfcbafbeeec8612963e56951ea062a98e39e7a795724c68a71673d3` |

Two repaired GATv2 lagged cells in v12 used `revision_v17_gatv2_delta_repair_20261202`, whose `train.py` hash is `5b19aa1fb80c580688e917715c075b8f6b2f3d2d95b4d2196ceacde879513120`. The release uses this **additive** v17 trainer: it adds the `gatv2_lags` branch and `LaggedGATv2` class while leaving the v4 branches intact. All other bundled runtime modules come from the v4 source tree. The release's delta pool builder was taken from the local revision script; the RADAR pre-onset builder is a path-parameterized version of the archived v15 script. Rebuilt pool hash parity and fresh-environment training parity must be checked by the user after preparing the original datasets.

The manifest covers **later revision jobs**, not every earlier run used in the manuscript. Raw datasets, model binaries, keyed prediction arrays, and per-run score JSONs are outside this code-only folder. The paper's reported numbers should be audited against their archived results, not regenerated from the run manifest without executing the jobs.

`configs/protocol_reference.json` stores 25 held-out split fingerprints and expected pool sizes extracted from the archived fold-seed results. `scripts/check_protocol.py` tests whether a rebuilt pool has the same graph counts and split membership. This is a necessary protocol check but does not establish raw-to-pool feature, label or edge parity. That stronger check needs an archived reference pool and `iotj_data.verify_pool`.

Performance variation should not be attributed to a new random holdout in the main protocol: its group rotations are fixed, and UOS validation selection is deterministic at split seed 42. Differences on rerun can arise from optimiser seeds, software/hardware numerical behaviour, or changed pool content. Compare the recorded pool hash, split fingerprint, command, and environment before interpreting any score difference.

The only code changes in this folder relative to the captured server modules are the v17 GATv2 addition, removal of legacy cache scripts and an internal audit script, optional-dependency skips in tests, portable replay/data scripts, and documentation. The core `rpl_shift.baselines.py` and raw-only `iotj_data.build_pools.py` byte hashes remain the same as the server versions above.
