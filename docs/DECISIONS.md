# Architecture Decision Records (ADRs)

## ADR-001: Single `src/fraud_ring` Python package layout
- Date: 2026-12-12
- Context (what problem or constraint): The platform spans 16 stages across tabular ML, graph construction, RAG retrieval, a LangGraph agent, and a FastAPI service. Loose scripts or notebooks quickly create circular imports and copy-paste duplication.
- Options considered (A, B, C):
  - A: Multiple top-level directories under `src/` (`src/data`, `src/models`, etc.) without a single root package.
  - B: One `src/fraud_ring/` package with focused subpackages (`data`, `features`, `models`, `graph_store`, `retrieval`, `agent`, `api`, `pipeline`, `evaluation`, `utils`).
  - C: Keep logic inside Jupyter notebooks under `notebooks/`.
- Decision: Option B (`src/fraud_ring/`).
- Why: One editable package keeps imports uniform (`from fraud_ring.config import load_config`), simplifies `pytest`/`mypy`/`ruff`, and lets notebooks stay thin wrappers.
- Consequences and risks: Every module must live inside the chosen subpackage hierarchy; moving modules later requires updating imports across `tests/` and `scripts/`.
- When I would revisit it: Only if the API or worker needed to be split into an independent deployable package.

## ADR-002: Stage 0 alignment without `docs/BLUEPRINT.md` and Kaggle token auth
- Date: 2026-12-12
- Context (what problem or constraint): `docs/BLUEPRINT.md` is not present in the repository, and Kaggle now supports `KAGGLE_API_TOKEN` without requiring legacy `KAGGLE_USERNAME`/`KAGGLE_KEY` environment variables.
- Options considered (A, B, C):
  - A: Block Stage 0 until `BLUEPRINT.md` is supplied and keep legacy `KAGGLE_USERNAME`/`KAGGLE_KEY` placeholders.
  - B: Document that `docs/BLUEPRINT.md` is missing, derive Stage 0 from `docs/ROADMAP.md`, and configure `.env.example` and `EnvSettings` around `KAGGLE_API_TOKEN`.
  - C: Guess `BLUEPRINT.md` contents from memory.
- Decision: Option B.
- Why: Never fabricate missing documentation, and avoid coupling Stage 1+ data downloads to legacy Kaggle credential variables when token auth is preferred.
- Consequences and risks: If `docs/BLUEPRINT.md` is added later with extra directories or settings, a small follow-up adjustment may be needed.
- When I would revisit it: When `docs/BLUEPRINT.md` is added to the repository or when implementing `scripts/download_data.py` in Stage 1.

## ADR-003: Cross-platform `Makefile` and lightweight Stage 0 dependency install
- Date: 2026-12-12
- Context (what problem or constraint): Development runs on Windows 11 (Python 3.13.1, `mingw32-make`), where `.venv` executables live under `.venv\Scripts\` and POSIX tools like `rm -rf` are absent in `cmd.exe`. Installing `torch` and `torch-geometric` in Stage 0 would slow setup unnecessarily.
- Options considered (A, B, C):
  - A: Write a Linux-only `Makefile` and install all optional dependency groups upfront.
  - B: Detect `OS=Windows_NT` in `Makefile`, use Python one-liners for `clean`, and install only `.[dev]` (core + dev) in `setup`, keeping `ml`/`graph`/`agent`/`retrieval`/`api` as optional extras in `pyproject.toml`.
  - C: Replace `Makefile` entirely with a PowerShell script.
- Decision: Option B.
- Why: Keeps standard `make setup`, `make test`, `make lint`, `make format`, and `make clean` workflows working on both Windows (`mingw32-make`) and POSIX while keeping Stage 0 fast and free of `torch` / `torch-geometric`.
- Consequences and risks: Windows users without a `make` alias on `PATH` run `mingw32-make <target>` (documented in `README.md` and `STAGE_00_repo.md`).
- When I would revisit it: When adding Stage 12+ Docker targets or CI workflows on Linux runners.

## ADR-004: Chunked CSV ingestion and defragmented dtype downcasting
- Date: 2026-12-12
- Context (what problem or constraint): `train_transaction.csv` has 590,540 rows and 394 columns (~1.85 GB raw in-memory as `float64`), and column-by-column reassignment across 436 merged columns triggers pandas block fragmentation warnings and slows processing.
- Options considered (A, B, C):
  - A: Read the entire CSV as `float64` in one call and mutate columns in place.
  - B: Read CSVs in 100,000-row chunks (early `float64 -> float32` downcast), merge, then reconstruct a single defragmented `DataFrame` in `optimize_memory()`.
  - C: Stream rows directly to SQLite before converting to Parquet.
- Decision: Option B.
- Why: Cuts peak RAM during ingestion, eliminates pandas `PerformanceWarning` fragmentation, and reduces runtime of synthetic tests from 44.7s to 12.98s while achieving a 49.84% memory reduction (`1848.18 MB -> 927.05 MB`).
- Consequences and risks: `before_mb` is accumulated across raw chunks before early downcasting; pandas 3.x string columns default to `StringDtype`, so `optimize_memory` checks `is_string_dtype` in addition to `is_object_dtype`.
- When I would revisit it: If dataset size grows past single-machine RAM and requires out-of-core Polars lazy scans.

## ADR-005: Chronological split tie-breaking on `TransactionDT`
- Date: 2026-12-12
- Context (what problem or constraint): Multiple IEEE-CIS transactions share the exact same `TransactionDT` second. A naive 70/15/15 row-index slice can place two simultaneous transactions into different splits.
- Options considered (A, B, C):
  - A: Slice strictly by integer row index (`0.70*N`, `0.85*N`) regardless of timestamp ties.
  - B: Sort by `(TransactionDT, TransactionID)` and shift split boundaries to the nearest tied-timestamp boundary so `max(train.TransactionDT) < min(val.TransactionDT)` and `max(val.TransactionDT) < min(test.TransactionDT)`.
  - C: Drop tied boundary rows.
- Decision: Option B.
- Why: Preserves all 590,540 transactions while guaranteeing strict chronological separation between splits (`10437996 < 10438003` and `13151840 < 13151880`).
- Consequences and risks: Split proportions may vary by a few rows around 70/15/15 when many transactions share a boundary timestamp (on IEEE-CIS, splits stayed at exact `0.70 / 0.15 / 0.15`).
- When I would revisit it: If future datasets had massive timestamp buckets that skew split ratios substantially.

## ADR-006: Grouped two-pointer sliding windows for strictly causal velocity features
- Date: 2026-12-19
- Context (what problem or constraint): Computing 1h, 24h, and 7d rolling sums, means, stds, and distinct partner counts (`card_distinct_devices_*`, `device_distinct_cards_*`) over 590,540 rows must exclude same-second events (`t_prev < t_curr`), avoid `numba` Python 3.13 compatibility risks, and run in under 5 minutes on a laptop.
- Options considered (A, B, C):
  - A: `polars` rolling expressions on time windows.
  - B: `numba`-compiled loops over sorted arrays.
  - C: Lexicographically sorted entity-group slices with a single-pass two-pointer sliding window + `Counter` processed in timestamp blocks.
- Decision: Option C.
- Why: Processing each unique-timestamp block `[idx : b_end]` before inserting that block into the active `1h`/`24h`/`7d` windows makes same-second exclusion exact by construction, matches the brute-force oracle test on 200 sampled rows, requires zero extra compiled dependencies beyond NumPy, and processed all 590,540 rows (full pipeline) in `146.214s` (`results/features_timing.json`).
- Consequences and risks: Assumes the dataset fits in laptop RAM during the concatenated velocity pass (`~927 MB` input); would need chunked/out-of-core partitioning only for much larger datasets.
- When I would revisit it: If row volume grows into tens of millions of transactions.

## ADR-007: Separate raw composite entity strings for causal velocity from train-fitted key vocabularies
- Date: 2026-12-19
- Context (what problem or constraint): Unseen cards or devices appearing for the first time in `val` or `test` map to `-1` in a train-fitted vocabulary. Grouping velocity windows by that `-1` ID would merge unrelated unseen entities into one fake history bucket.
- Options considered (A, B, C):
  - A: Map `card_key` and `device_key` to train vocabularies first, then compute velocity features.
  - B: Compute backward velocity features using deterministic row-level key strings (`card1|addr1|P_emaildomain` and `DeviceType|DeviceInfo|id_30|id_31`), and separately apply train-fitted vocabularies (`-1` for unseen) and frequency maps (`0.0` for unseen) inside `FeaturePipeline.transform()`.
  - C: Fit entity key vocabularies on train+val+test.
- Decision: Option B.
- Why: Option A leaks unrelated unseen cards into one bucket; Option C leaks future vocabulary IDs. Option B keeps unseen val/test entities isolated for their own backward velocity while keeping all learned encodings strictly train-fitted.
- Consequences and risks: Null `device_key` (when `has_identity == 0`) must remain `pd.NA` (`-1` factorized code) so non-identity rows never share a velocity group; enforced and tested.
- When I would revisit it: Never for tabular velocity; graph construction in Stage 6 will apply its own train-fitted hub capping.

## ADR-008: Early stopping on `first_metric_only=True` (validation AUC) with `scale_pos_weight`
- Date: 2026-12-30
- Context (what problem or constraint): LightGBM trains with `scale_pos_weight = 27.43431` (computed from the imbalanced train split) and logs both `auc` and `binary_logloss`. By default, `lgb.early_stopping()` monitors *all* metrics and stops if *any* metric stops improving.
- Options considered (A, B, C):
  - A: Keep default `first_metric_only=False` and monitor both `auc` and `binary_logloss`.
  - B: Set `first_metric_only=True` so early stopping monitors validation `auc` only, then repair probability scale using validation-only isotonic calibration.
  - C: Remove `scale_pos_weight` and drop class weighting.
- Decision: Option B.
- Why: In the initial run with Option A, class weighting shifted raw predicted probabilities upward after tree 1, raising unweighted validation `binary_logloss` and causing early stopping at `best_iteration = 1` (test ROC-AUC `0.8275`, tied leaves giving `Recall@1%FPR = 0.0`). Switching to `first_metric_only=True` trained to `best_iteration = 284`, lifting held-out test ROC-AUC to `0.90124` (raw) / `0.90082` (calibrated) while keeping isotonic calibration for probability alignment.
- Consequences and risks: Isotonic calibration introduces small flat step ties, slightly lowering calibrated `PR-AUC` (`0.50319 -> 0.487195`) and shifting actual test FPR at `tau_fpr1` to `0.008328` (vs target `0.01`). Both raw and calibrated metrics are logged transparently in `results/tier1_metrics.json`.
- When I would revisit it: When comparing probability calibrators (Platt / temperature scaling vs isotonic) or optimizing directly for PR-AUC / focal loss.

## ADR-009: Native LightGBM TreeSHAP (`pred_contrib=True`), `float32` single-row path, and `tau_gate` explanation gating
- Date: 2026-12-30
- Context (what problem or constraint): Tier 1 must score every incoming payment under a 10 ms P95 budget on CPU while producing human-readable top-5 explanations for flagged transactions. Calling pandas or `shap.TreeExplainer` per row adds avoidable overhead and memory allocations.
- Options considered (A, B, C):
  - A: Use the external `shap` package (`shap.TreeExplainer`) on every transaction.
  - B: Use LightGBM's native C++ `predict(pred_contrib=True)` (exact TreeSHAP), pass contiguous `np.float32` `(1, n_features)` arrays, cache `IsotonicRegression` `(X_thresholds_, y_thresholds_)` knots for `np.interp` scalar calibration, and compute SHAP strictly when `score > tau_gate`.
  - C: Retrain a smaller LightGBM model upfront to reduce latency before measuring.
- Decision: Option B.
- Why: Requires zero extra dependencies, achieves `0.0` max absolute difference against pandas batch scoring, meets the 10 ms target by ~80x (score-only P95 `0.1239` ms on `13th Gen Intel(R) Core(TM) i5-13420H`), and avoids paying the ~100x SHAP cost (score+SHAP P50 `8.2597` ms, P95 `9.2884` ms) on ~94% of normal traffic (`results/tier1_latency.json`).
- Consequences and risks: `score_row` expects categorical features encoded as their pandas category codes (`-1 -> NaN`) in `float32` numpy arrays. `explain_row` displays numeric codes for raw categorical columns unless decoded in a later API/UI layer (Stage 12+).
- When I would revisit it: If Tier 1 switches to a non-LightGBM model family or if Tier 1 traffic requires batched/async GPU scoring.
