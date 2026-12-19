# Stage 02 — Causal Feature Pipeline
- Status: done
- Dates: 2026-12-19
- Git commit / tag: uncommitted (pending Stage 2 commit / `v0.2-stage2`)
- Time spent: NOT MEASURED

## 1. Goal (one sentence)
Engineer 486 leakage-free tabular and behavioral velocity features across the 590,540-transaction timeline using strictly earlier events for rolling history and the `train` split only for learned statistics.

## 2. What I built (files and what each one does)
- `src/fraud_ring/features/feature_pipeline.py`: Implements `compute_causal_velocity_features()` (grouped two-pointer sliding windows with same-second exclusion) and `FeaturePipeline` (`fit`, `transform`, `build_manifest`, `save`, `load` via `joblib`).
- `scripts/build_features.py`: Loads `data/processed/{train,val,test}.parquet`, computes causal velocity features on the concatenated timeline, fits `FeaturePipeline` on `train` only, transforms all three splits, and writes `data/processed/features_{train,val,test}.parquet`, `data/processed/feature_manifest.json`, `models/feature_pipeline.joblib`, and `results/features_timing.json`.
- `tests/test_stage2_features.py`: Verifies the 200-row brute-force causal oracle, row-shuffle invariance, train-only `transform(val)` statistics, target-correlation sanity (`|corr| <= 0.95`), forbidden-column exclusion, and `joblib` persistence.
- `Makefile` & `pyproject.toml`: Pinned `joblib==1.6.0` and added the `make features` target.

## 3. How it works (plain English, as if explaining to a friend; add a small diagram if it helps)
Imagine checking whether a credit card swipe looks suspicious at 2:15 PM. You are allowed to ask: *"How many times was this card swiped in the last hour before 2:15 PM?"* or *"How many different phones touched this card in the past week?"*—**but you are never allowed to peek at 2:16 PM, or even another transaction in the exact same second `2:15:00`**.

Stage 2 concatenates `train + val + test` in strict time order so validation and test cards can look backward into earlier months, processes every timestamp block *before* inserting it into the `1h`/`24h`/`7d` sliding windows, and fits all frequency counts, key vocabularies, and category lists on `train` only.

```text
train + val + test (590,540 rows sorted by time)
   │
   ├─▶ compute_causal_velocity_features()  ──▶ 30 strictly past-only features (t_prev < t_curr)
   │
   ├─▶ FeaturePipeline.fit(train_only)     ──▶ learns vocabs, frequencies, category levels
   │
   └─▶ FeaturePipeline.transform(each split) ─▶ features_{train,val,test}.parquet + feature_manifest.json
```

### Feature Groups (What each group does and why it catches fraud)
- **`basic` (`12` features):** Captures transaction size (`log1p_amt`, `amount_cents`), cyclical time (`tx_hour_sin/cos`, `tx_dow_sin/cos`), `email_match`, `has_identity`, and per-group missingness (`missing_count_{C,D,V,id}`) because fraudsters often transact at unusual hours, use mismatched emails, or leave abnormal missing-field patterns.
- **`entity_keys` (`4` features):** Maps composite card, device, email, and address identifiers (`card_key`, `device_key`, `email_key`, `addr_key`) to train-fitted integer IDs so models can spot repeat entities while isolating unseen val/test keys (`-1`).
- **`velocity_card` (`16` features):** Counts and summarizes a card's strictly past transaction count, amount sum/mean/std (`1h`/`24h`/`7d`), time gap (`card_secs_since_prev_tx`), `card_amt_zscore`, and distinct devices used (`24h`/`7d`) to catch rapid card testing, sudden spend spikes, and device-hopping.
- **`velocity_device` (`14` features):** Tracks a device's strictly past transaction count, amount statistics (`1h`/`24h`/`7d`), and distinct card fan-out (`24h`/`7d`) when identity exists, exposing shared fraud-ring phones or browsers cycling through stolen cards.
- **`frequency` (`9` features):** Encodes how common an entity or identifier (`card1`, `addr1`, email domains, `DeviceInfo`, and composite keys) was in the `train` split (`0.0` if unseen), helping distinguish rare burner domains/devices from everyday high-volume entities without target leakage.
- **`categorical` (`31` features):** Preserves categorical payment and identity attributes (`ProductCD`, `card4`, `card6`, email domains, `M1`–`M9`, `DeviceType`, `DeviceInfo`, `id_*`) as LightGBM-ready `category` columns with levels frozen from `train`.
- **`raw_numeric` (`400` features):** Carries forward the numeric IEEE-CIS amount, card, address, distance, `C`, `D`, `V`, and numeric `id_*` signals as `float32`/`int*`, excluding forbidden ID, label, and raw timestamp columns (`TransactionID`, `isFraud`, `TransactionDT`, `event_idx`, `is_synthetic`, `ring_id`).

## 4. How to run it (exact commands)
```powershell
make setup
make test
make lint
make features
```

## 5. Results (copied from results/*.json, never typed by hand)
| Metric | Value | Source file |
|---|---|---|
| Total runtime (seconds) | 146.214 | `results/features_timing.json` |
| Throughput (rows / second) | 4038.87 | `results/features_timing.json` |
| Total rows processed (train / val / test) | 590540 (413378 / 88581 / 88581) | `results/features_timing.json` |
| Total model feature columns | 486 | `results/features_timing.json` |
| Group counts (`basic` / `entity_keys` / `velocity_card` / `velocity_device` / `frequency` / `categorical` / `raw_numeric`) | 12 / 4 / 16 / 14 / 9 / 31 / 400 | `results/features_timing.json` |

## 6. Problems I hit and how I fixed them
- `mypy src` flagged `joblib` for missing type stubs; added `joblib.*` to `ignore_missing_imports` overrides in `pyproject.toml`.
- `pd.Categorical(raw_cat, categories=levels)` triggered `Pandas4Warning` when unseen categories appeared in validation/test; masked unseen values to `pd.NA` first so behavior is warning-free and forward-compatible.
- The 200-row brute-force oracle test initially failed on `pd.NA` equality in pandas 3.1.2 and ran slowly due to inner `.iloc` lookups; pre-extracting column lists kept the exact naive $O(N)$ per-row check while running in seconds.

## 7. Decisions and trade-offs (link the DECISIONS.md entries)
- See `ADR-006` (grouped two-pointer sliding windows for causal velocity) and `ADR-007` (separate raw composite strings for velocity grouping vs train-fitted key vocabularies) in [docs/DECISIONS.md](../DECISIONS.md).

## 8. What I learned (5 bullets)
- Computing velocity features requires separating "who is the entity" (deterministic row-level string) from "how common is it in training" (train-only vocabulary/frequency map), otherwise unseen validation cards collide into `-1`.
- Processing unique-timestamp blocks before updating sliding windows guarantees same-second events never leak into each other.
- A slow, explicit brute-force oracle test is the most reliable check against off-by-one window bounds or accidental future peeking.
- Pandas 3.x raises strict errors on assigning out-of-range integers into downcast `int16` columns and warns on unseen `Categorical` values unless handled explicitly.
- Keeping excluded columns (`TransactionID`, `isFraud`, `TransactionDT`, `event_idx`) in the Parquet files as metadata while removing them from `feature_manifest.json["feature_columns"]` makes downstream training safe and explicit.

## 9. Interview talking points (3-5 bullets, including 1 limitation)
- Engineered `486` causal and behavioral features across `590,540` transactions in `146.214s` (`4,038.87` rows/s) using single-pass grouped sliding windows with strict same-second exclusion (`t_prev < t_curr`).
- Validated zero look-ahead leakage with a brute-force oracle test over 200 random rows, row-shuffle invariance checks, and strict train-only fitting for frequency maps, entity vocabularies, and categorical levels.
- **Limitation:** Rolling velocity features use raw `card1|addr1|P_emaildomain` and `DeviceType|DeviceInfo|id_30|id_31` exact string matches; minor variations in browser/OS version strings create separate `device_key` values.

## 10. Resume line (draft, with real numbers)
Engineered `486` causal behavioral and tabular features across `590,540` IEEE-CIS transactions in `146.214s` (`4,038.87` rows/s), enforcing strict train-only statistics and proving zero look-ahead leakage with a 200-row brute-force oracle verification test.

## 11. Open questions and next step
- Next stage: **Stage 3 — Tier 1 rule baseline, LightGBM, isotonic calibration, and 1%-FPR threshold selection**.
