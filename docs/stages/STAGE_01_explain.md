# Stage 01 — Explain It To Me

## 1. The Idea in Simple Words (with an Everyday Analogy)

Stage 1 turns raw, oversized CSV files into **clean, fast, honest timelines** ready for machine learning.

Think of organizing **six months of security camera logs and visitor sign-in sheets** at a bank:
- Every customer who walks in gets a main transaction entry (`train_transaction.csv`), while only about **1 in 4** (`24.42%`) also signed in on a separate tablet with their phone/device details (`train_identity.csv`).
- If you threw away everyone who didn't touch the tablet (**INNER JOIN**), you would lose **75.58%** of your transactions. Instead, Stage 1 keeps every transaction and staples the tablet note on when it exists (**LEFT JOIN**), adding a `has_identity` (`0`/`1`) tag.
- Next, you shrink thick paper binders into compact folders (`optimize_memory` cuts RAM by **49.84%**: `1848.18 MB -> 927.05 MB`) and file them **strictly by date and time**—never shuffling!
- Finally, you lock **Months 1–4 (70%)** in the **Train** drawer, **Month 5 (15%)** in the **Validation** drawer, and **Month 6 (15%)** in the **Test** drawer, making sure two visitors who arrived in the exact same second never get split across two drawers.

---

## 2. Walkthrough of Main Files (in Data Flow Order)

1. **`scripts/download_data.py`**
   - **Goes in:** `configs/default.yaml` paths (`data/raw`) + `KAGGLE_API_TOKEN` from `.env` (via `load_config()`).
   - **Comes out:** `data/raw/train_transaction.csv` and `data/raw/train_identity.csv` downloaded from the `ieee-fraud-detection` Kaggle competition (only the labeled `train_*` files; never prints secrets; fails cleanly if credentials or competition rules acceptance are missing).

2. **`src/fraud_ring/data/ingest.py`** (`ingest_raw_data` -> `ingest_frames`)
   - **Goes in:** The two raw CSVs, read in `100,000`-row chunks (`_read_csv_in_chunks`) with early `float64 -> float32` downcasting.
   - **Comes out:** One combined, defragmented DataFrame of `590,540` rows and `436` columns: validated for unique non-null `TransactionID`, `LEFT JOIN`ed with `has_identity` (`0/1`), sorted by `(TransactionDT, TransactionID)`, and stamped with `event_idx = 0..590539`.

3. **`src/fraud_ring/features/memory_optimizer.py`** (`optimize_memory`)
   - **Goes in:** The merged `DataFrame` (with `float64`/`int64`/string columns).
   - **Comes out:** `(optimized_df, report)` where floats become `float32`, integers shrink to the smallest safe signed integer (`int8`/`int16`/`int32`), low-cardinality text (`nunique / non_null < 0.5`) becomes `category`, and `report` measures `1848.18 MB -> 927.05 MB` (`49.84%` reduction).

4. **`src/fraud_ring/data/split.py`** (`temporal_split` & `save_splits_and_manifest`)
   - **Goes in:** The chronologically sorted `DataFrame` and split ratios (`0.70 / 0.15 / 0.15`).
   - **Comes out:**
     - `data/processed/train.parquet` (`413,378` rows, `TransactionDT` `86400..10437996`)
     - `data/processed/val.parquet` (`88,581` rows, `TransactionDT` `10438003..13151840`)
     - `data/processed/test.parquet` (`88,581` rows, `TransactionDT` `13151880..15811131`)
     - `data/processed/split_manifest.json` with row counts, fraud rates, identity coverage, time ranges, and SHA-256 hashes for every file.

5. **`scripts/eda_report.py`** (`generate_eda_report`) & **`scripts/update_results_md.py`**
   - **Goes in:** The three Parquet files + `split_manifest.json`.
   - **Comes out:** `results/eda.json` (written via `save_result()`), 5 PNG charts under `docs/figures/`, and an updated `docs/RESULTS.md` ledger.

---

## 3. Six Hiring-Manager Interview Questions & Model Answers

1. **Why did you use a strict chronological split instead of a stratified random split?**
   - *Model answer:* In fraud detection, patterns evolve over time across `182.0` days (`590,540` rows). A random split lets the model train on future fraud tactics and get tested on earlier days (temporal leakage), inflating metrics artificially. My `temporal_split()` in `src/fraud_ring/data/split.py` enforces `max(train) < min(val) < min(test)` (`10437996 < 10438003` and `13151840 < 13151880`), with fraud rates of `3.52%` (train), `3.43%` (val), and `3.48%` (test) recorded in `results/eda.json`.

2. **Why isn't accuracy a useful metric on this dataset, and what did you measure in Stage 1?**
   - *Model answer:* Overall fraud is only `3.499%` (`20,663` of `590,540` rows in `results/eda.json`), so a dummy model predicting "not fraud" every time gets `96.5%` accuracy while catching zero fraud. Stage 1 focuses on data health and split integrity (`182.0` days, `44.87%` missing cells, `24.42%` identity coverage); model metrics (ROC-AUC, PR-AUC, Recall@1%FPR) are **NOT MEASURED** until Stage 3.

3. **Why use a LEFT JOIN instead of an INNER JOIN between transactions and identity?**
   - *Model answer:* `train_identity.csv` only covers `24.42%` (`0.244239`) of transactions overall—and drops to `17.67%` in validation and `21.07%` in test (`results/eda.json`). An INNER JOIN would discard ~75.6% of all payments and bias the model. My `ingest_frames()` in `src/fraud_ring/data/ingest.py` uses `how="left"`, verifies the row count stays `590,540`, and adds an explicit `has_identity` (`0/1`) flag.

4. **What happens if two transactions share the exact same `TransactionDT` at the 70% or 85% split boundary?**
   - *Model answer:* A naive slice could put two simultaneous events into different splits. `_adjust_boundary_for_ties()` in `src/fraud_ring/data/split.py` shifts the cutoff to the nearest boundary where `TransactionDT` actually changes, guaranteeing strict separation (`max(train) < min(val)` and `max(val) < min(test)`) while keeping all rows.

5. **How did you avoid running out of RAM on a laptop when loading a 436-column CSV dataset?**
   - *Model answer:* `_read_csv_in_chunks()` in `src/fraud_ring/data/ingest.py` reads CSVs in `100,000`-row chunks and downcasts `float64` to `float32` immediately, then `optimize_memory()` in `src/fraud_ring/features/memory_optimizer.py` shrinks ints to `int8`/`int16`/`int32`, converts low-cardinality strings (`nunique / non_null < 0.5`) to `category`, and constructs the output `DataFrame` in one dictionary pass (avoiding pandas block fragmentation). Measured footprint dropped from `1848.18 MB` to `927.05 MB` (`49.84%` reduction in `results/eda.json`).

6. **What surprised you in the Stage 1 EDA that will affect later stages?**
   - *Model answer:* Three findings from `results/eda.json`: (1) identity coverage shifts sharply over time (`26.59%` train -> `17.67%` val -> `21.07%` test), so device graph edges are sparse; (2) `214` of `436` columns are over `50%` missing (`12` are over `90%` missing); and (3) `card1` has `13,553` distinct values while `P_emaildomain` has only `59`, meaning email domains like `gmail.com` will create massive hubs that must be capped in Stage 6.

---

## 4. Three Things That Could Silently Go Wrong (and Which Tests Catch Them)

1. **Temporal leakage across split boundaries due to tied `TransactionDT` timestamps or unsorted input**
   - *Silent failure:* If incoming rows aren't sorted before slicing, or if a split boundary cuts through two rows with the same `TransactionDT`, future/simultaneous rows leak across train/val/test.
   - *Test that catches it:* `test_chronological_split_and_manifest_integrity` in `tests/test_stage1_data.py` generates shuffled rows with deliberate duplicate `TransactionDT` ties (`make_synthetic_ieee_cis`) and asserts `train.TransactionDT.max() < val.TransactionDT.min()` and `val.TransactionDT.max() < test.TransactionDT.min()`, plus zero `TransactionID` overlap.

2. **Identity join silently dropping unmatched transactions or duplicating matched rows**
   - *Silent failure:* Using an `INNER JOIN` (or joining on a non-unique ID) silently discards ~75% of transactions or inflates row counts, corrupting fraud rates.
   - *Test that catches it:* `test_ingest_left_join_ordering_and_uniqueness` checks `len(ingested) == len(tx_df)`, `ingested["TransactionID"].is_unique`, and `sum(has_identity) == len(id_df)`, while `test_ingest_rejects_duplicate_transaction_ids` verifies duplicate `TransactionID` rows raise `ValueError`.

3. **Stale/corrupted Parquet files or accidentally leaking credentials in download logs**
   - *Silent failure:* Overwriting or truncating a Parquet split silently breaks downstream training, or printing Kaggle error details exposes `KAGGLE_API_TOKEN`.
   - *Test that catches it:* `test_chronological_split_and_manifest_integrity` recomputes SHA-256 digests on every Parquet file and verifies row counts, fraud counts, and min/max timestamps match `split_manifest.json`; `test_download_data_fails_cleanly_without_credentials` verifies missing credentials raise a clean `RuntimeError` without leaking secrets.
