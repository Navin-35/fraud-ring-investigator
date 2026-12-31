# Stage 04 — TreeSHAP Explanations and Single-Row Latency
- Status: done
- Dates: 2026-12-30
- Git commit / tag: pending commit (milestone tag `m1-tier1`)
- Time spent: ~15 min (including 20,000-call latency benchmark)

## 1. Goal (one sentence)
Add plain-English top-5 TreeSHAP explanations gated behind `tau_gate` and measure honest single-threaded single-row latency on real test transactions.

## 2. What I built (files and what each one does)
- `configs/feature_names.yaml`: Maps named engineered/raw features to plain-English labels and provides prefix templates for anonymous IEEE-CIS columns (e.g., `C13` → `"Vesta engineered feature C13"`, `V258` → `"Vesta engineered feature V258"`, `D*`, `M*`, `id_*`).
- `src/fraud_ring/models/lgbm_scorer.py`: Extended `Tier1Scorer` with:
  - `load_feature_names(...)` and `resolve_plain_name(...)`
  - `set_calibrator(...)` caching isotonic knot arrays `(X_thresholds_, y_thresholds_)` for fast scalar `np.interp` calibration
  - `score_row(features) -> float` (fast `np.float32` single-row path, `num_threads=1`)
  - `explain_row(features, top_k=5) -> list[dict]` using native LightGBM `predict(pred_contrib=True)`
  - `score_and_explain_row(features, tau_gate=None) -> tuple[float, list[dict] | None]` computing SHAP **only** when `score > tau_gate`
  - Backwards-compatible `Tier1Scorer.load(...)` accepting optional `calibrator_path`, `thresholds_path`, `feature_names_path`, and `tau_gate`
- `scripts/benchmark_latency.py`: Pre-converts `features_test.parquet` to a contiguous `np.float32` matrix (verifying `0.0` max diff vs. pandas batch predictions), warms up 500 calls, times 20,000 single-row single-threaded calls for both score-only and score+SHAP, prints a readable flagged test row explanation, and writes `results/tier1_latency.json`.
- `tests/test_stage4_shap_latency.py`: 5 synthetic unit tests verifying SHAP additivity (`tol=1e-5`), calibrated single-row parity, `explain_row` schema and sorting, `feature_names.yaml` resolution, and `tau_gate` gating.
- `Makefile`: Added `latency` target.
- `README.md`: Updated Tier 1 stub with measured numbers from `results/tier1_*.json` and `results/tier_thresholds.json`.

## 3. How it works (plain English, as if explaining to a friend; add a small diagram if it helps)
Every payment passes through **Tier 1** (`score_row`). Inside the timed path we skip pandas entirely and pass a single flat `float32` NumPy row straight into LightGBM's C++ booster with `num_threads=1`, then map the raw score through cached isotonic regression knots.

If the score is low (most normal payments), we stop immediately — **no SHAP is computed**. Only when the calibrated score crosses `tau_gate` (`0.12844`, about the top 5–6% of traffic) do we call `explain_row`, which uses LightGBM's built-in **TreeSHAP** (`pred_contrib=True`) to measure how much each feature pushed this payment's log-odds risk score up or down. We pick the top 5 features by magnitude and attach readable names from `configs/feature_names.yaml`.

```text
transaction row (float32, 486 features)
        │
        ▼
  score_row()  ── ~0.08 ms (P50) ──► calibrated score
                                           │
                     score <= tau_gate ────┴──── score > tau_gate
                           │                           │
                     return (score, None)      explain_row() (TreeSHAP)
                                               ~8.26 ms (P50) → top-5 reasons
```

## 4. How to run it (exact commands)
```bash
make test
make lint
make latency
```

Or run the benchmark directly:
```bash
.venv\Scripts\python.exe scripts/benchmark_latency.py
```

## 5. Results (copied from results/*.json, never typed by hand)
**Hardware & runtime (`results/tier1_latency.json`):**
- CPU: `13th Gen Intel(R) Core(TM) i5-13420H`
- RAM: `15.65` GB
- OS: `Windows 11 (10.0.26300)`
- Python: `3.13.1` | LightGBM: `4.7.0` | NumPy: `2.5.5`
- Model: `284` trees, `486` features, `num_threads=1`
- Warm-up: `500` calls | Timed calls: `20000` real test rows
- Single-row `float32` vs. pandas batch max abs diff: `0.0`

| Metric | Value | Source file |
|---|---|---|
| Score-only P50 | `0.081` ms | `results/tier1_latency.json` |
| Score-only P95 | `0.1239` ms | `results/tier1_latency.json` |
| Score-only P99 | `0.2401` ms | `results/tier1_latency.json` |
| Score-only mean / max | `0.0913` ms / `33.2135` ms | `results/tier1_latency.json` |
| Meets P95 < 10 ms target | `true` | `results/tier1_latency.json` |
| Score + SHAP P50 | `8.2597` ms | `results/tier1_latency.json` |
| Score + SHAP P95 | `9.2884` ms | `results/tier1_latency.json` |
| Score + SHAP P99 | `10.9441` ms | `results/tier1_latency.json` |
| Score + SHAP mean / max | `8.4153` ms / `33.0781` ms | `results/tier1_latency.json` |

**Sample flagged test row explanation (`test_row_index=20`, calibrated score `0.345912 > tau_gate=0.12844`, `results/tier1_latency.json`):**
1. Vesta engineered feature V258 (`V258=2.0`): `shap=+0.7938` (`increases_risk`)
2. Identity signal id_31 (`id_31=51.0`): `shap=+0.6652` (`increases_risk`)
3. Card type (e.g., credit, debit) (`card6=1.0`): `shap=+0.4379` (`increases_risk`)
4. Vesta engineered feature C13 (`C13=1.0`): `shap=+0.2838` (`increases_risk`)
5. Purchaser email domain (`P_emaildomain=19.0`): `shap=-0.2250` (`decreases_risk`)

## 6. Problems I hit and how I fixed them
- **Wrong logger helper import:** `scripts/benchmark_latency.py` initially imported `configure_logging` instead of `get_logger(name, level)` and defaulted `config_path` to `None`. Fixed both before running the benchmark.
- **Generic Windows CPU string:** `platform.processor()` returned only `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`. Added a `winreg` lookup on Windows to record the exact CPU brand (`13th Gen Intel(R) Core(TM) i5-13420H`).
- **Lint cleanup:** Removed one unused `Path` import and wrapped two lines exceeding 100 chars.

## 7. Decisions and trade-offs (link the DECISIONS.md entries)
- **ADR-009:** Use LightGBM native `pred_contrib=True` (TreeSHAP), contiguous `np.float32` single-row arrays, cached isotonic knots (`np.interp`), and gate explanations strictly behind `score > tau_gate`.

## 8. What I learned (5 bullets)
- Native LightGBM TreeSHAP (`pred_contrib=True`) adds zero extra dependencies and guarantees `sum(shap) + bias == raw_margin` to floating-point precision.
- Computing SHAP is ~100× slower than scoring (`8.26 ms` vs `0.08 ms` P50), which is why gating explanations behind `tau_gate` matters in production.
- Avoiding pandas and scikit-learn inside the single-row path keeps P95 latency at `0.1239 ms` — ~80× under the 10 ms target.
- Cold-start warm-up prevents fake latency spikes, and reporting latency without CPU/RAM/OS/version metadata is meaningless.
- Max latency spikes (`~33 ms` once in 20,000 calls) come from OS scheduling jitter on a laptop, which is why P50/P95/P99 tell the real story.

## 9. Interview talking points (3-5 bullets, including 1 limitation)
- "Tier 1 runs on every payment; SHAP only runs for flagged ones, so I measured both paths separately."
- On a single thread of a laptop i5-13420H, score-only P95 is `0.1239 ms` while score+SHAP P95 is `9.2884 ms` — gating saves ~100× compute on ~94% of traffic.
- Verified bit-for-bit parity (`0.0` max absolute difference) between the fast `float32` NumPy serving path and the pandas training/eval path.
- **Limitation:** Many top IEEE-CIS features are anonymous Vesta columns (`V258`, `C13`) and raw categorical values currently appear as integer category codes; decoding categorical labels back to strings (e.g., `"credit"`, `"gmail.com"`) will improve analyst readability in the UI/agent stage.

## 10. Resume line (draft, with real numbers)
Built a sub-1 ms Tier-1 fraud scorer (P95 `0.1239 ms` single-threaded on Intel i5-13420H, 15.65 GB RAM) returning top-5 native TreeSHAP reasons for flagged transactions (`0.90082` calibrated test ROC-AUC, `0.388258` Recall@1%FPR).

## 11. Open questions and next step
- **Milestone M1 reached** (tag `m1-tier1`).
- Optional follow-up later (Stage 12 API/UI): decode categorical integer codes (`id_31=51.0`, `card6=1.0`, `P_emaildomain=19.0`) back to human-readable strings using the fitted `FeaturePipeline` vocabularies.
- **Next stage:** Stage 5 — Synthetic fraud rings, benign look-alikes, and the golden evaluation set.
