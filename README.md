# Fraud Ring Investigator

**Status:** Work in progress (Stage 0 — Repository skeleton, environment, and documentation system).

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

## Metrics

All model, latency, and evaluation metrics are **NOT MEASURED** yet. Measured results will be populated in [docs/RESULTS.md](docs/RESULTS.md) from `results/*.json` in later stages.
