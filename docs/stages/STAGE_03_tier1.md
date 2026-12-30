# Stage 03 — Tier 1: Rule Baseline, LightGBM, Calibration and Thresholds
- Status: done
- Dates: 2026-12-30
- Git commit / tag: uncommitted (pending Stage 3 commit / `v0.3-stage3`)
- Time spent: NOT MEASURED

## 1. Goal (one sentence)
Build the fast Tier 1 tabular fraud gate—comparing an 8-rule baseline against a class-weighted LightGBM model with validation-only isotonic calibration—and freeze operating thresholds for held-out future evaluation.

## 2. What I built (files and what each one does)
- `src/fraud_ring/evaluation/metrics.py`: Implements `roc_auc`, `pr_auc`, `find_threshold_at_fpr`, `recall_at_fpr`, `precision_at_threshold`, `alert_rate`, `confusion_matrix_dict`, `bootstrap_ci` (1,000 resamples), and `evaluate_predictions`.
- `src/fraud_ring/models/rules_baseline.py`: Implements `RuleBaseline` with 8 hand-written weighted heuristic rules scored in `[0, 1]` as the ablation floor.
- `src/fraud_ring/models/lgbm_scorer.py`: Implements `Tier1Scorer` wrapping LightGBM (`scale_pos_weight` computed from train, early stopping on validation `auc`, native `category` support, learning-curve capture, saved to `models/lgbm.txt` and `results/lgbm_params.json`).
- `src/fraud_ring/models/calibration.py`: Implements `IsotonicCalibrator` (fitted strictly on validation predictions, saved to `models/calibrator.joblib`), `threshold_at_fpr`, and `threshold_at_traffic_fraction`.
- `scripts/train_tier1.py`: Trains on `features_train.parquet`, early-stops/calibrates/thresholds on `features_val.parquet`, evaluates frozen thresholds on `features_test.parquet`, writes `results/tier1_metrics.json`, `results/tier_thresholds.json`, `results/lgbm_params.json`, and saves 4 plots (`06`–`09`) to `docs/figures/`.
- `tests/test_stage3_tier1.py`: Verifies `threshold_at_fpr` and `recall_at_fpr` on toy data, isotonic monotonicity, rule-baseline bounds, bootstrap CI determinism, and spy assertions proving `fit()` and calibration never see `test`.
- `pyproject.toml` & `Makefile`: Pinned `lightgbm==4.7.0` and `scikit-learn==1.10.0`, added `make tier1`.

## 3. How it works (plain English, as if explaining to a friend; add a small diagram if it helps)
Stage 3 builds the **airport fast scanner**:
1. First, a simple **8-rule checklist** (`RuleBaseline`) gives us a minimum score to beat (`0.6425` test ROC-AUC).
2. Next, **LightGBM** learns 284 decision trees from the oldest **70%** (`train`), stopping when its ranking score (`auc`) on **validation** (the next **15%**) peaks. Because fraud is rare (`3.5%`), it uses `scale_pos_weight = 27.43` so mistakes on fraud count ~27× more during training.
3. Because class weighting distorts raw probabilities, **isotonic calibration** gently reshapes the validation scores so "0.30" roughly means "30% chance of fraud."
4. Finally, we pick two cutoffs on **validation only**, **freeze them**, and measure what happens on the future **test** month (never peeking at test to tune!):
   - `tau_fpr1 = 0.355634`: aims for `1%` false positives on good payments. On the future test split, FPR drifted to **`0.83%`** (`0.008328`), catching **`38.83%`** of fraud with **`62.70%`** precision!
   - `tau_gate = 0.12844`: sends roughly the top **`5%`** of payments to Tier 2 (the graph model). On test, **`5.92%`** of traffic crossed that gate—holding **`58.22%`** of all test fraud!

```text
features_train ──▶ LightGBM.fit (scale_pos_weight=27.43, best_iter=284)
features_val   ──▶ early stop (AUC) ──▶ IsotonicCalibrator.fit ──▶ freeze tau_fpr1 & tau_gate
features_test  ──▶ score once with frozen model + calibrator + thresholds ──▶ results/tier1_metrics.json
```

## 4. How to run it (exact commands)
```powershell
make setup
make test
make lint
make tier1
```

## 5. Results (copied from results/*.json, never typed by hand)
| Metric | Value | Source file |
|---|---|---|
| `best_iteration` | 284 | `results/lgbm_params.json` |
| `scale_pos_weight` | 27.43431 | `results/lgbm_params.json` |
| Training + eval elapsed (s) | 362.89 | `results/tier1_metrics.json` |
| Rule baseline — val / test ROC-AUC | 0.643589 / 0.642479 `[0.63334, 0.650961]` | `results/tier1_metrics.json` |
| Rule baseline — val / test PR-AUC | 0.064596 / 0.058271 | `results/tier1_metrics.json` |
| Rule baseline — test Recall@1%FPR | 0.002271 `[0.000657, 0.00409]` | `results/tier1_metrics.json` |
| LightGBM raw — val / test ROC-AUC | 0.922992 / 0.90124 `[0.895291, 0.907141]` | `results/tier1_metrics.json` |
| LightGBM raw — val / test PR-AUC | 0.569596 / 0.50319 | `results/tier1_metrics.json` |
| LightGBM raw — test Recall@1%FPR | 0.405449 `[0.385092, 0.422109]` | `results/tier1_metrics.json` |
| LightGBM calibrated — val / test ROC-AUC | 0.924137 / 0.90082 `[0.894752, 0.906959]` | `results/tier1_metrics.json` |
| LightGBM calibrated — val / test PR-AUC | 0.558786 / 0.487195 | `results/tier1_metrics.json` |
| LightGBM calibrated — test Recall@1%FPR | 0.388258 `[0.371303, 0.405232]` | `results/tier1_metrics.json` |
| Frozen `tau_fpr1` (calibrated / raw) | 0.355634 / 0.779316 | `results/tier_thresholds.json` |
| Actual FPR at `tau_fpr1` (val / test) | 0.006629 / 0.008328 | `results/tier_thresholds.json` |
| Frozen `tau_gate` (~5% target) | 0.12844 | `results/tier_thresholds.json` |
| Gate traffic share (val / test) | 0.055429 / 0.0592 | `results/tier_thresholds.json` |
| Gate fraud recall (val / test) | 0.634451 / 0.582225 | `results/tier_thresholds.json` |
| Top 5 features by gain | `V258`, `V70`, `C14`, `DeviceInfo`, `P_emaildomain` | `results/tier1_metrics.json` |

### Sanity Check
- Held-out test ROC-AUC is `0.90124` (raw) / `0.90082` (calibrated), squarely inside the expected `0.85–0.93` range on a strict chronological split (no leakage flag triggered).
- Validation (`0.9230`) is higher than test (`0.9012`), which is expected under temporal drift over 6 months.

## 6. Problems I hit and how I fixed them
- **Early stopping at tree 1:** With `scale_pos_weight=27.43431`, unweighted validation `binary_logloss` worsened after round 1 even while validation `auc` climbed, causing default `lgb.early_stopping()` to halt at `best_iteration=1` (`test ROC-AUC = 0.8275`). Setting `first_metric_only=True` (`ADR-008`) fixed it immediately (`best_iteration=284`, `test ROC-AUC = 0.90124`).
- Fixed two minor `mypy` typing annotations in `rules_baseline.py` and `lgbm_scorer.py`.

## 7. Decisions and trade-offs (link the DECISIONS.md entries)
- See `ADR-008` (early stopping on `first_metric_only=True` validation AUC with `scale_pos_weight`) in [docs/DECISIONS.md](../DECISIONS.md).

## 8. What I learned (5 bullets)
- Always pass `first_metric_only=True` when using `scale_pos_weight` with `["auc", "binary_logloss"]`, otherwise unweighted logloss stops training after 1 tree.
- Frozen validation thresholds do not produce the exact same FPR on future test traffic (`0.66%` val vs `0.83%` test at `tau_fpr1 = 0.355634`; raw `1.00%` val vs `1.24%` test)—reporting this drift honestly matters.
- Isotonic calibration creates flat probability steps (ties), slightly shifting ranking metrics (`PR-AUC` `0.5032 -> 0.4872`) while making probabilities meaningful.
- Sending only `5.92%` of future test traffic through `tau_gate` already captures `58.22%` of all fraud—showing both the power and the blind spot (~42% never reaches Tier 2) of a cascade.
- Bootstrap 95% confidence intervals confirm LightGBM (`0.895–0.907`) decisively beats the rule baseline (`0.633–0.651`).

## 9. Interview talking points (3-5 bullets, including 1 limitation)
- Trained a class-weighted LightGBM on `486` causal features with a strict chronological split: test ROC-AUC `0.9012 [0.8953, 0.9071]` raw (`0.9008 [0.8948, 0.9070]` calibrated) vs `0.6425` for an 8-rule baseline.
- Chose calibration and both thresholds (`tau_fpr1`, `tau_gate`) exclusively on validation, froze them, and reported real future-period FPR drift (`0.0083` calibrated / `0.0124` raw) and gate recall (`58.22%` fraud in `5.92%` traffic).
- Diagnosed and fixed a real early-stopping interaction between `scale_pos_weight` and unweighted `binary_logloss` (`best_iteration=1 -> 284`).
- **Limitation:** About `41.78%` of future fraud scores below `tau_gate = 0.12844` and would never reach Tier 2 in a strict cascade—something we will quantify directly in Stage 8.

## 10. Resume line (draft, with real numbers)
Trained a class-weighted LightGBM with validation-only isotonic calibration on a strict temporal IEEE-CIS split: held-out test ROC-AUC `0.9008 [0.8948, 0.9070]`, PR-AUC `0.4872`, Recall@1%FPR `0.3883 [0.3713, 0.4052]` (vs `0.6425` ROC-AUC rule baseline), capturing `58.22%` of test fraud inside `5.92%` gated traffic.

## 11. Open questions and next step
- Next stage: **Stage 4 — TreeSHAP explanations and single-row latency benchmarking** (`pred_contrib=True`, measuring score-only vs score+SHAP latency).
