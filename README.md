# Fraud Ring Investigator

**Status:** Milestone M1 reached (Stages 0–4 complete — leakage-safe features, calibrated Tier 1 LightGBM, TreeSHAP explanations, and latency benchmark).

A 3-tier fraud detection and investigation platform built for chronological replay on the IEEE-CIS Fraud Detection dataset:

- **Tier 1 (LightGBM + TreeSHAP):** Fast tabular scoring and per-transaction explanations.
- **Tier 2 (Heterogeneous GNN):** GraphSAGE ring detection across shared cards, devices, emails, and addresses.
- **Tier 3 (LangGraph Investigator):** Read-only evidence gathering, hybrid policy retrieval, and human-approved case disposition (`interrupt()`).

## Quickstart

```bash
make setup
make test
make lint
```

> On Windows without a `make` alias on `PATH`, run `mingw32-make setup`, `mingw32-make test`, and `mingw32-make lint`.

## Repository Layout

- `src/fraud_ring/`: Main Python package (`data`, `features`, `models`, `graph_store`, `retrieval`, `agent`, `api`, `pipeline`, `evaluation`, `utils`)
- `configs/`: YAML configuration (`default.yaml`)
- `scripts/`: Utility and pipeline entry-point scripts (`update_results_md.py`)
- `tests/`: Automated `pytest` suite using synthetic fixtures only
- `results/`: Machine-generated JSON metrics ledger (no manually typed metrics)
- `docs/`: Roadmap, build log, ADRs, stage reports, and generated results summary

## Metrics (Tier 1 — Milestone M1)

All values below are read directly from `results/tier1_metrics.json`, `results/tier_thresholds.json`, and `results/tier1_latency.json` (full ledger in [docs/RESULTS.md](docs/RESULTS.md)).

### Detection quality (held-out future test split, 88,581 rows)

| Model | Test ROC-AUC (95% CI) | Test PR-AUC | Recall@1%FPR (95% CI) | Source |
|---|---|---|---|---|
| Rule baseline | `0.642479` `[0.63334, 0.650961]` | `0.058271` | `0.002271` `[0.000657, 0.00409]` | `results/tier1_metrics.json` |
| LightGBM (raw) | `0.90124` `[0.895291, 0.907141]` | `0.50319` | `0.405449` `[0.385092, 0.422109]` | `results/tier1_metrics.json` |
| LightGBM (calibrated) | `0.90082` `[0.894752, 0.906959]` | `0.487195` | `0.388258` `[0.371303, 0.405232]` | `results/tier1_metrics.json` |

- Frozen validation thresholds (`results/tier_thresholds.json`): `tau_fpr1 = 0.355634` (actual test FPR `0.008328`), `tau_gate = 0.12844` (routes `0.0592` of test traffic, capturing `0.582225` of all test fraud).

### Single-row latency (single thread, 20,000 test rows after 500 warm-up calls)

Hardware: `13th Gen Intel(R) Core(TM) i5-13420H`, `15.65` GB RAM, `Windows 11 (10.0.26300)`, Python `3.13.1`, LightGBM `4.7.0`.

| Path | P50 (ms) | P95 (ms) | P99 (ms) | Source |
|---|---|---|---|---|
| Score only (every payment) | `0.081` | `0.1239` | `0.2401` | `results/tier1_latency.json` |
| Score + top-5 TreeSHAP (flagged only, `score > tau_gate`) | `8.2597` | `9.2884` | `10.9441` | `results/tier1_latency.json` |

Tier 2 (GNN) and Tier 3 (LangGraph agent) metrics are **NOT MEASURED** yet.
