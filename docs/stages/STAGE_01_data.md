# Stage 01 — Data Ingestion, Memory Optimization and Temporal Split
- Status: done
- Dates: 2026-12-12
- Git commit / tag: uncommitted (pending Stage 1 commit / `v0.1-stage1`)
- Time spent: NOT MEASURED

## 1. Goal (one sentence)
Download the labeled IEEE-CIS training tables safely, reduce their memory footprint, merge transactions with sparse device identity records using a LEFT join, and save strictly chronological 70/15/15 Parquet splits with a hashed manifest and EDA report.

## 2. What I built (files and what each one does)
- `scripts/download_data.py`: Downloads `train_transaction.csv` and `train_identity.csv` from Kaggle (`ieee-fraud-detection`) using `KAGGLE_API_TOKEN` from `.env`, printing clear errors for missing credentials or unaccepted competition rules without revealing secrets.
- `src/fraud_ring/features/memory_optimizer.py`: Downcasts `float64` to `float32`, shrinks integer columns to the smallest safe signed integer dtype (`int8`/`int16`/`int32`), converts low-cardinality string columns to `category`, and returns `(optimized_df, report)`.
- `src/fraud_ring/data/ingest.py`: Reads raw CSVs in 100,000-row chunks, validates unique non-null `TransactionID` keys, LEFT-joins `train_transaction` with `train_identity`, adds `has_identity` (`0`/`1`), sorts by `(TransactionDT, TransactionID)`, assigns unique `event_idx = 0..N-1`, and runs `optimize_memory()`.
- `src/fraud_ring/data/split.py`: Splits sorted events chronologically (`0.70 / 0.15 / 0.15`), shifts boundaries when needed so tied `TransactionDT` rows never span two splits, writes `data/processed/{train,val,test}.parquet`, and records SHA-256 hashes and split statistics in `data/processed/split_manifest.json`.
- `scripts/eda_report.py`: Generates `results/eda.json` and 5 plots under `docs/figures/` (`01_weekly_fraud_rate.png` through `05_entity_cardinality.png`).
- `tests/fixtures/synthetic_ieee_cis.py` & `tests/test_stage1_data.py`: Generate a synthetic 2,000-row IEEE-CIS-shaped fixture (zero real Kaggle rows) and verify memory reduction, LEFT-join row preservation, unique `TransactionID`, strict chronological separation across splits, SHA-256 manifest accuracy, EDA generation, and safe download error handling.
- `Makefile` & `pyproject.toml`: Added pinned `data` extras (`pandas==3.1.2`, `pyarrow==26.0.1`, `numpy==2.5.5`, `matplotlib==3.11.2`, `kaggle==2.2.5`, `six==1.17.0`) and `make data`.

## 3. How it works (plain English, as if explaining to a friend; add a small diagram if it helps)
**What is temporal leakage?** Imagine grading a stock-picking model by randomly shuffling January–June trades into training and test piles. The model trains on Tuesday's market crash and gets "tested" on Monday right before it—seeing patterns from the future. In fraud detection, attackers change tactics over time, so a random split makes a model look much smarter in testing than it will ever be in production.

To prevent temporal leakage, Stage 1 puts all **590,540** transactions in strict time order (`TransactionDT`), trains on the oldest **70%**, tunes thresholds on the next **15%**, and evaluates on the newest **15%**—moving split cutoffs slightly whenever multiple payments share the exact same second so identical timestamps never straddle two splits.

```text
data/raw/train_transaction.csv (590,540 rows) ─┐
                                               ├─▶ LEFT JOIN on TransactionID
data/raw/train_identity.csv (sparse ~24.4%) ───┘       │
                                                       ▼
                                        Sort (TransactionDT, TransactionID)
                                        + event_idx + memory downcast (49.84% smaller)
                                                       │
                         ┌─────────────────────────────┼─────────────────────────────┐
                         ▼                             ▼                             ▼
             train.parquet (70%, 413,378)   val.parquet (15%, 88,581)    test.parquet (15%, 88,581)
```

## 4. How to run it (exact commands)
```powershell
make setup
make test
make lint
make data
```

## 5. Results (copied from results/*.json and split_manifest.json, never typed by hand)
| Metric | Value | Source file |
|---|---|---|
| Total rows | 590540 | `results/eda.json` |
| Total columns | 436 | `results/eda.json` |
| Memory before optimization (MB) | 1848.1757 | `results/eda.json` |
| Memory after optimization (MB) | 927.0525 | `results/eda.json` |
| Memory reduction (%) | 49.84 | `results/eda.json` |
| Overall fraud rate | 0.03499 (20,663 fraud rows) | `results/eda.json` / `split_manifest.json` |
| Overall identity coverage | 0.244239 | `results/eda.json` |
| Time span (days) | 182.0 | `results/eda.json` |
| Train rows / fraud rate / identity coverage | 413378 / 0.035169 / 0.265885 | `results/eda.json` |
| Train `TransactionDT` range | 86400 to 10437996 | `results/eda.json` |
| Val rows / fraud rate / identity coverage | 88581 / 0.034341 / 0.17672 | `results/eda.json` |
| Val `TransactionDT` range | 10438003 to 13151840 | `results/eda.json` |
| Test rows / fraud rate / identity coverage | 88581 / 0.034804 / 0.210745 | `results/eda.json` |
| Test `TransactionDT` range | 13151880 to 15811131 | `results/eda.json` |
| Cardinality (`card1` / `addr1` / `P_emaildomain` / `DeviceInfo`) | 13553 / 332 / 59 / 1786 | `results/eda.json` |
| Columns >50% / >90% missing | 214 / 12 (44.87% overall missing) | `results/eda.json` |

### Surprising findings to watch in later stages
- **Identity coverage drops after training:** `26.59%` of train transactions have an identity row, compared to only `17.67%` in validation and `21.07%` in test. Device graph edges and identity features are therefore sparse and non-stationary across time.
- **Mild fraud-rate shift across splits:** Overall fraud stays near `3.5%` (`3.52%` train, `3.43%` val, `3.48%` test), with sharper week-to-week spikes visible in `docs/figures/01_weekly_fraud_rate.png`.
- **High missingness & hub skew:** `214` of `436` columns are over `50%` missing, and `P_emaildomain` has only `59` distinct values across `590,540` rows (confirming that popular domains like `gmail.com` will act as huge hubs unless capped in Stage 6).
- **Memory reduction (`49.84%`):** Slightly below the blueprint's ~60% estimate because `pandas 3.1.2` uses `StringDtype` for raw text columns and many IEEE-CIS columns are numeric `float32` / `category`.

## 6. Problems I hit and how I fixed them
- `kaggle==2.2.5` failed on import with `ModuleNotFoundError: No module named 'six'` because `six` is omitted from its pip metadata; added `six==1.17.0` to the `data` extra in `pyproject.toml`.
- Merging 436 columns and downcasting one column at a time triggered pandas `PerformanceWarning: DataFrame is highly fragmented`; fixed by building the downcast `DataFrame` in one dictionary pass (`pd.DataFrame(converted_cols)`).
- `!tests/fixtures/**` in `.gitignore` accidentally re-included `tests/fixtures/__pycache__/`; added `tests/fixtures/__pycache__/` and `tests/fixtures/*.py[cod]` ignore rules underneath it.

## 7. Decisions and trade-offs (link the DECISIONS.md entries)
- See `ADR-004` (chunked CSV ingestion and defragmented dtype downcasting) and `ADR-005` (chronological split tie-breaking on `TransactionDT`) in [docs/DECISIONS.md](../DECISIONS.md).

## 8. What I learned (5 bullets)
- A `LEFT JOIN` is mandatory when joining `train_transaction` with `train_identity` because `75.58%` of transactions have no identity record; an `INNER JOIN` would throw away three-quarters of the data.
- Reading large CSVs in chunks and reconstructing the downcast DataFrame once avoids both peak-RAM spikes and pandas block fragmentation.
- Chronological splits must respect timestamp ties so identical `TransactionDT` seconds never cross between train, validation, and test.
- Recording SHA-256 digests in `split_manifest.json` ensures later stages can verify they are reading the exact unmodified split files.
- High-cardinality (`card1`: `13,553`) vs low-cardinality (`P_emaildomain`: `59`) entity counts explain why email domains create giant hubs if left uncapped in graph stages.

## 9. Interview talking points (3-5 bullets, including 1 limitation)
- Built a leakage-safe temporal ingestion pipeline over `590,540` IEEE-CIS transactions (`182.0` days), guaranteeing `max(train) < min(val) < min(test)` with tie-safe boundaries and SHA-256 manifest verification.
- Preserved sparse identity coverage (`24.42%` overall, dropping to `17.67%` in val) via `LEFT JOIN` + an explicit `has_identity` indicator instead of dropping unmatched rows.
- Cut in-memory footprint by `49.84%` (`1848.18 MB -> 927.05 MB`) through chunked ingestion, `float32`/small-int downcasting, and categorical encoding.
- **Limitation:** IEEE-CIS `TransactionDT` is an anonymized relative offset (seconds from an arbitrary start), not real UTC timestamps, and `test_*.csv` Kaggle files lack labels so only `train_*` is split locally.

## 10. Resume line (draft, with real numbers)
Built a leakage-safe temporal ingestion pipeline for `590,540` IEEE-CIS transactions: LEFT-joined sparse device identity records (`24.42%` coverage), cut memory footprint by `49.84%` (`1848.18 MB -> 927.05 MB`), and enforced strict chronological `70/15/15` splits verified by a SHA-256 manifest and automated synthetic tests.

## 11. Open questions and next step
- Next stage: **Stage 2 — Causal feature pipeline** (`src/fraud_ring/features/feature_pipeline.py`, rolling velocity features using only strictly earlier events, and a brute-force look-ahead oracle test).
