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
