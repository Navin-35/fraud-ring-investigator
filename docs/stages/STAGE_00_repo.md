# Stage 00 — Repo Skeleton, Environment and Documentation System
- Status: done
- Dates: 2026-12-12
- Git commit / tag: uncommitted (pending Stage 0 commit / `v0.0-stage0`)
- Time spent: NOT MEASURED

## 1. Goal (one sentence)
Set up a clean, reproducible Python package layout, configuration loader, utility helpers, smoke tests, and self-documenting templates before writing any data or modeling code.

## 2. What I built (files and what each one does)
- `pyproject.toml`: Defines the `fraud-ring-investigator` package (`src/` layout, Python `>=3.11`), pinned Stage 0 core/dev packages, optional dependency groups (`ml`, `graph`, `agent`, `retrieval`, `api`), and `pytest`/`ruff`/`mypy` settings.
- `Makefile`: Provides `setup`, `test`, `lint`, `format`, and `clean` targets that work on both Windows and Linux/macOS.
- `.gitignore` and `.env.example`: Keep raw/processed datasets, models, virtual environments, and `.env` secrets out of Git while documenting `KAGGLE_API_TOKEN` (modern Kaggle token auth) and future service variables.
- `configs/default.yaml`: Stores shared seeds (`42`), folder paths, `0.70 / 0.15 / 0.15` temporal split ratios, cascade fractions (`target_fpr: 0.01`, `tier2_fraction: 0.05`, `tier3_fraction: 0.01`), and `hub_cap_percentile: 99.5`.
- `src/fraud_ring/__init__.py` and 10 subpackages (`data`, `features`, `models`, `graph_store`, `retrieval`, `agent`, `api`, `pipeline`, `evaluation`, `utils`): Establish clean import paths across the project.
- `src/fraud_ring/config.py`: Loads `configs/default.yaml` and `.env` using `pydantic-settings`, validates split ratios, and masks secrets using `SecretStr`.
- `src/fraud_ring/utils/seed.py`: Applies deterministic seeding (`PYTHONHASHSEED`, `random`, and optional libraries if installed).
- `src/fraud_ring/utils/logging.py`: Configures structured console logging without duplicate handlers.
- `src/fraud_ring/utils/results.py`: Provides `save_result()` to save experiment metrics to `results/<name>.json` with timestamp, git commit, seed, and hardware metadata.
- `scripts/update_results_md.py`: Reads all `results/*.json` files and regenerates `docs/RESULTS.md`.
- `tests/test_smoke.py`: Verifies package imports, config validation, secret masking, seed determinism, logger behavior, `save_result()` JSON schema, and `update_results_md.py`.
- `docs/templates/` (`STAGE_REPORT.md`, `BUILD_LOG_ENTRY.md`, `ADR.md`), `docs/BUILD_LOG.md`, `docs/DECISIONS.md`, `docs/RESULTS.md`, and `README.md`: Standardize documentation across all stages.

## 3. How it works (plain English, as if explaining to a friend; add a small diagram if it helps)
Think of Stage 0 as building the workbench and filing cabinet before cooking or repairing anything. Instead of scattering code across loose notebooks where imports break and settings get copy-pasted, every piece of Python code lives inside one package folder (`src/fraud_ring/`).

When any script starts, it reads its settings from one YAML file (`configs/default.yaml`) and any private keys from `.env` (which Git ignores) through `config.py`. Every test or training script will later write its measurements into `results/*.json` using `save_result()`, and `scripts/update_results_md.py` automatically turns those JSON files into `docs/RESULTS.md` so no numbers are ever typed by hand.

```text
configs/default.yaml + .env ──▶ src/fraud_ring/config.py ──▶ pipeline / tests
                                                                    │
docs/RESULTS.md ◀── scripts/update_results_md.py ◀── results/*.json ◀┘ (via save_result)
```

## 4. How to run it (exact commands)
```powershell
make setup
make test
make lint
.venv\Scripts\python.exe scripts/update_results_md.py
```

## 5. Results (copied from results/*.json, never typed by hand)
| Metric | Value | Source file |
|---|---|---|
| Model / benchmark metrics | NOT MEASURED | `results/*.json` (empty in Stage 0) |

## 6. Problems I hit and how I fixed them
- `docs/BLUEPRINT.md` was missing from the repository, so Stage 0 structure was derived from `docs/ROADMAP.md` and documented in `ADR-002` rather than fabricating missing content.
- `make` was initially missing from `PATH` on Windows (`mingw32-make` was available), so GNU `make` (`ezwinports.make` 4.4.1) was installed via `winget` and the `Makefile` detects `OS=Windows_NT` to invoke `.venv\Scripts\python.exe` cleanly.
- Initial `mypy src` run reported two typing errors (`ctypes.windll` return type in `results.py` and `_env_file` keyword argument in `config.py`); both were resolved with explicit typing and a scoped `SettingsConfigDict` helper.

## 7. Decisions and trade-offs (link the DECISIONS.md entries)
- See `ADR-001` (single `src/fraud_ring` package layout), `ADR-002` (missing `BLUEPRINT.md` + `KAGGLE_API_TOKEN` auth), and `ADR-003` (cross-platform `Makefile` + lightweight Stage 0 dependencies) in [docs/DECISIONS.md](../DECISIONS.md).

## 8. What I learned (5 bullets)
- A `src/` package layout installed in editable mode (`pip install -e ".[dev]"`) ensures tests import the exact package code without path hacks.
- `pydantic` and `pydantic-settings` catch invalid configuration (such as split ratios that do not sum to `1.0`) immediately at startup while keeping secret tokens masked with `SecretStr`.
- Keeping heavy optional dependency groups (`torch`, `torch-geometric`, `langgraph`) separated in `pyproject.toml` keeps initial setup fast and focused.
- Standardizing `results/*.json` upfront makes it impossible to accidentally invent metrics in later reports.
- Running `ruff` and `mypy` early catches subtle type issues before the codebase grows.

## 9. Interview talking points (3-5 bullets, including 1 limitation)
- Started with an installable, typed `src/` Python package, YAML-driven config validation, and `pytest`/`ruff`/`mypy` automation rather than ad-hoc notebooks.
- Separated secret environment settings (`SecretStr`, `.env`) from shareable experiment configuration (`configs/default.yaml`) so secrets cannot leak into JSON result logs.
- Built a deterministic results ledger (`save_result()` + `update_results_md.py`) so every reported metric traces back to a machine-written JSON artifact.
- **Limitation:** Stage 0 includes only smoke tests and synthetic checks; no IEEE-CIS data is downloaded and no model metrics exist yet (`NOT MEASURED`).

## 10. Resume line (draft, with real numbers)
Designed a modular, typed Python 3.11+ package skeleton with Pydantic configuration validation, automated `pytest`/`ruff`/`mypy` checks, and a machine-generated JSON results ledger (`results/*.json`) for reproducible ML experimentation.

## 11. Open questions and next step
- Confirm whether `docs/BLUEPRINT.md` will be added locally or if `docs/ROADMAP.md` remains the primary reference.
- Next stage: **Stage 1 — Data ingestion, memory optimization, and strict temporal split**.
