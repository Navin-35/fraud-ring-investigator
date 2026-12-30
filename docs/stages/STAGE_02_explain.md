# Stage 02 — Explain It To Me

## 1. The Idea in Simple Words (with an Everyday Analogy)

Stage 2 turns raw payment columns into **behavioral clues about what each card and device was doing right before this purchase**, without ever peeking into the future.

Think of a **bank teller reviewing a card swipe at 2:15:00 PM**:
- The teller is allowed to look backward at the ledger from **before 2:15:00 PM**: *"How many times did this card swipe in the last hour? How many different phones touched this card over the last 7 days? Is \$900 way above this card's usual spend?"*
- The teller is **strictly forbidden** from looking at **2:15:01 PM**, or even another swipe happening in the **same second `2:15:00`**.
- Meanwhile, any lookup table of *"how common is gmail.com or this card?"* (`frequency` maps, integer key vocabularies, category levels) is written down using **only the Train months** (`fit(train_df)`), so future Validation/Test popularity never leaks backward.

---

## 2. Walkthrough of Main Files (in Data Flow Order)

1. **`data/processed/{train,val,test}.parquet` (Input from Stage 1)**
   - **Goes in:** The chronologically split Parquet tables (`413,378` train, `88,581` val, `88,581` test; `590,540` total rows).
   - **Comes out:** Loaded into `scripts/build_features.py` in strict chronological order.

2. **`src/fraud_ring/features/feature_pipeline.py` — `build_entity_key_strings()` & `compute_causal_velocity_features()`**
   - **Goes in:** Concatenated `train + val + test` timeline (`590,540` rows) so validation and test transactions can look backward into earlier months.
   - **Comes out:** `30` causal velocity features (`16` per `card_key`, `14` per `device_key`). Rows are grouped by deterministic composite strings (`card1|addr1|P_emaildomain` and `DeviceType|DeviceInfo|id_30|id_31` when `has_identity == 1`), sorted by `(TransactionDT, TransactionID)`, and processed in same-second blocks `[idx : b_end]` *before* inserting those rows into the `1h`, `24h`, and `7d` sliding windows.

3. **`src/fraud_ring/features/feature_pipeline.py` — `FeaturePipeline.fit(train_with_vel)`**
   - **Goes in:** **Only the `train` split** (`413,378` rows).
   - **Comes out:** Frozen train-only lookup tables:
     - `key_vocabs_` (`card_key`, `device_key`, `email_key`, `addr_key` -> integer IDs; unseen becomes `-1`)
     - `freq_maps_` (train share for `card1`, `addr1`, `P_emaildomain`, `R_emaildomain`, `DeviceInfo`, and the 4 entity keys; unseen becomes `0.0`)
     - `categorical_levels_` (`31` LightGBM-ready `category` columns; unseen masked to `pd.NA`).

4. **`src/fraud_ring/features/feature_pipeline.py` — `FeaturePipeline.transform(...)`**
   - **Goes in:** Each split (`train`, `val`, `test`) separately.
   - **Comes out:** `486` model feature columns across 7 groups (`12` basic, `4` entity_keys, `16` velocity_card, `14` velocity_device, `9` frequency, `31` categorical, `400` raw_numeric) plus preserved metadata columns (`TransactionID`, `isFraud`, `TransactionDT`, `event_idx`) excluded from `feature_columns_`.

5. **`scripts/build_features.py` & `scripts/update_results_md.py`**
   - **Goes in:** Transformed splits and fitted `FeaturePipeline`.
   - **Comes out:**
     - `data/processed/features_{train,val,test}.parquet`
     - `data/processed/feature_manifest.json` (`486` columns, dtypes, group counts, and excluded columns)
     - `models/feature_pipeline.joblib`
     - `results/features_timing.json` (`146.214s` total, `4,038.87` rows/s) and updated `docs/RESULTS.md`.

6. **`tests/test_stage2_features.py`**
   - **Goes in:** Synthetic IEEE-CIS timelines (`600` dense rows with tied timestamps and missing identities).
   - **Comes out:** Automated proof of zero look-ahead leakage (200-row brute-force oracle), shuffle invariance, train-only `val` transforms, `|corr| <= 0.95`, forbidden-column exclusion, and `joblib` save/load equivalence (`20/20` tests passing).

---

## 3. Six Hiring-Manager Interview Questions & Model Answers

1. **Why did you compute velocity features on the concatenated `train + val + test` timeline instead of inside each split separately?**
   - *Model answer:* A card in early Validation (day 121) needs its real history from late Train (day 120), otherwise every validation/test card starts "cold" at the split boundary. Because `compute_causal_velocity_features()` only looks strictly backward (`t_prev < t_curr`), concatenating the timeline lets Validation and Test read past history without leaking any future rows, whereas frequency maps and category vocabularies are still fitted strictly on `train` (`413,378` rows).

2. **How did you handle multiple transactions that occur in the exact same `TransactionDT` second?**
   - *Model answer:* In `_compute_entity_velocity_arrays()`, rows within each entity group are processed in same-second blocks `[idx : b_end]`. All rows at timestamp `t_curr` are scored using only the active window from `t_prev < t_curr` *before* any row from `[idx : b_end]` is added to the `1h`, `24h`, and `7d` counters. That prevents same-second leakage and makes output completely independent of input row order.

3. **Why did you separate raw composite key strings for velocity grouping from train-fitted integer vocabularies for model inputs?**
   - *Model answer:* Unseen cards in `val` or `test` map to `-1` in `key_vocabs_`. If you grouped velocity windows by that `-1` ID, thousands of unrelated unseen cards in `val`/`test` would merge into one corrupted history bucket (`ADR-007`). Grouping velocity by raw deterministic strings keeps every unseen card isolated while keeping encoded IDs strictly train-fitted.

4. **How did you prove your sliding-window optimization has no off-by-one or future-leakage bugs?**
   - *Model answer:* I wrote `test_brute_force_oracle_velocity_features` in `tests/test_stage2_features.py`, which randomly picks `200` rows from a synthetic timeline containing tied timestamps and missing identities, recomputes all `30` card/device velocity features using a slow, obvious loop filtering strictly `t_other < t_curr`, and asserts agreement (`pytest.approx`). All `20/20` tests pass.

5. **Why didn't you include `TransactionID`, `isFraud`, `TransactionDT`, or `event_idx` in `feature_columns_`?**
   - *Model answer:* `isFraud` is the label, `TransactionID` and `event_idx` are monotonic temporal IDs that memorize dataset position, and raw `TransactionDT` lets a tree split on absolute calendar time instead of generalizable behavior. They stay in the Parquet files only as metadata for evaluation/graph indexing and are explicitly blocked via `EXCLUDED_COLUMNS` in `feature_manifest.json`.

6. **How fast did Stage 2 run on the full IEEE-CIS dataset, and what would break at 100x scale?**
   - *Model answer:* On all `590,540` rows (`486` features), `scripts/build_features.py` finished in `146.214s` (`4,038.87` rows/s, measured in `results/features_timing.json`). At 100x scale (~59M rows), concatenating all columns in single-machine RAM would overflow, so we would partition by entity-key hash or stream rolling states out-of-core. Model metrics are **NOT MEASURED** until Stage 3.

---

## 4. Three Things That Could Silently Go Wrong (and Which Tests Catch Them)

1. **Off-by-one window boundaries or same-second future leakage**
   - *Silent failure:* Using `<= t_curr` instead of `< t_curr` lets a transaction see itself or simultaneous fraudulent bursts, inflating offline scores while failing in real-time scoring.
   - *Test that catches it:* `test_brute_force_oracle_velocity_features` checks `200` random rows (including deliberate tied `TransactionDT` timestamps) against an independent loop strictly enforcing `t_other < t_curr`.

2. **Validation/test entity frequencies leaking into `transform(val)`**
   - *Silent failure:* Refitting `value_counts()` or category levels inside `transform()` leaks validation distribution and unseen category counts into features.
   - *Test that catches it:* `test_transform_val_uses_train_fitted_stats_only` injects unseen `card1` and `P_emaildomain` values into `val` and verifies unseen frequencies stay `0.0`, unseen keys stay `-1`, unseen categories become `NaN`, and known cards keep exact `train`-only frequencies.

3. **Row-order dependence or accidental target/ID columns slipping into model inputs**
   - *Silent failure:* Processing ties in input order makes features non-reproducible, or leaving `isFraud`/`TransactionDT` inside the feature list gives 1.00 AUC by cheating.
   - *Test that catches it:* `test_shuffle_input_order_invariance` verifies shuffled inputs produce identical outputs per `TransactionID`, `test_excluded_columns_never_in_feature_list` verifies all `EXCLUDED_COLUMNS` stay out of `feature_columns_`, and `test_no_feature_highly_correlated_with_target` catches `|corr| > 0.95`.
