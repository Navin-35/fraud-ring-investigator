# Stage 00 — Explain It To Me

## 1. The Idea in Simple Words (with an Everyday Analogy)

Before writing any fraud-detection model, Stage 0 builds the **foundation and rules of the workshop**.

Think of setting up a **commercial kitchen** before cooking a single meal:
- You put ingredients, tools, and trash bins in labeled places (`src/fraud_ring/`, `configs/`, `data/`, `results/`, `docs/`).
- You write down the exact recipe measurements on a laminated card (`configs/default.yaml`) so every chef cooks the same dish, and lock the safe key in a separate drawer (`.env` ignored by `.gitignore`) so nobody prints it on a receipt.
- You install a scale and a notebook (`save_result()` + `scripts/update_results_md.py`) so every dish's weight and cost is recorded automatically instead of guessed from memory.
- You test that the stove turns on and the scale reads zero before service starts (`tests/test_smoke.py`, `ruff`, `mypy`).

Without Stage 0, ML projects turn into messy notebooks with broken imports, hardcoded magic numbers, accidental secret leaks, and metrics copied by hand.

---

## 2. Walkthrough of Main Files (in Data & Control Flow Order)

1. **`pyproject.toml` & `Makefile`**
   - **Goes in:** Python version rule (`>=3.11`), pinned Stage 0 core/dev libraries, optional extra groups (`ml`, `graph`, `agent`, `retrieval`, `api`), and developer commands (`setup`, `test`, `lint`, `format`, `clean`).
   - **Comes out:** An isolated `.venv` with `fraud_ring` installed in editable mode, plus repeatable `make setup`, `make test`, and `make lint` commands.

2. **`configs/default.yaml` + `.env.example` (`.env`)**
   - **Goes in:** Shared non-secret settings (`seed: 42`, `0.70/0.15/0.15` split ratios, cascade thresholds `0.01`/`0.05`/`0.01`, `hub_cap_percentile: 99.5`) in YAML, and secret placeholders (`KAGGLE_API_TOKEN`, `GOOGLE_API_KEY`, etc.) in `.env.example`.
   - **Comes out:** A clean separation between shareable experiment settings (tracked in Git) and private tokens (excluded by `.gitignore`).

3. **`src/fraud_ring/config.py`**
   - **Goes in:** Paths to `configs/default.yaml` and optional `.env` / environment variables.
   - **Comes out:** A validated `AppConfig` Python object (`load_config()`). It fails immediately if split ratios do not add up to `1.0`, masks tokens with `SecretStr`, and exports non-secret settings via `to_safe_dict()`.

4. **`src/fraud_ring/utils/seed.py` & `src/fraud_ring/utils/logging.py`**
   - **Goes in:** An integer seed (`set_seed(42)`) or logger name + level (`get_logger(name, level)`).
   - **Comes out:** Reproducible random sequences (`PYTHONHASHSEED`, `random.seed`, and optional libraries if installed) and a formatted `logging.Logger` that never attaches duplicate handlers.

5. **`src/fraud_ring/utils/results.py`**
   - **Goes in:** `save_result(name, stage, metrics, config, seed, results_dir)` from any script or experiment.
   - **Comes out:** A standardized `results/<name>.json` file containing `stage`, `name`, `created_at`, `git_commit`, `seed`, `hardware` (`cpu`, `ram_gb`, `gpu`), `config`, and `metrics`.

6. **`scripts/update_results_md.py`**
   - **Goes in:** All JSON files under `results/*.json`.
   - **Comes out:** An auto-generated Markdown ledger in `docs/RESULTS.md` (currently showing no measured metrics because `results/*.json` is empty in Stage 0).

7. **`tests/test_smoke.py`**
   - **Goes in:** Synthetic inputs and temporary folders (`tmp_path`, `monkeypatch`).
   - **Comes out:** Automated verification (`8 passed in 1.49s`) proving imports, config validation, secret masking, seeding, logging, `save_result()`, and `update_results_md.py` work together.

---

## 3. Six Hiring-Manager Interview Questions & Model Answers

1. **Why use a `src/fraud_ring/` Python package layout instead of starting directly in Jupyter notebooks?**
   - *Model answer:* Putting code in `src/fraud_ring/` installed in editable mode (`pyproject.toml`) means scripts, tests, and notebooks all import the exact same tested functions (`from fraud_ring.config import load_config`). Notebooks stay thin wrappers, and tools like `pytest`, `ruff`, and `mypy` can verify every module automatically (8/8 smoke tests and 15 source files type-checked with 0 errors in Stage 0). Model metrics at Stage 0 are **NOT MEASURED**.

2. **How do you make sure API keys or Kaggle tokens never end up in Git or experiment logs?**
   - *Model answer:* `.gitignore` blocks `.env` and `.env.*` (while keeping `.env.example`, which uses `KAGGLE_API_TOKEN=`). In `src/fraud_ring/config.py`, `EnvSettings` wraps sensitive fields in Pydantic `SecretStr`, so `repr(cfg)` masks them, and `AppConfig.to_safe_dict()` explicitly excludes `env` before anything is saved to `results/*.json`. This is verified by `test_config_masks_secrets` in `tests/test_smoke.py`.

3. **How do you prevent yourself from accidentally misreporting or fabricating ML metrics?**
   - *Model answer:* Every measurement script must call `save_result()` in `src/fraud_ring/utils/results.py`, which writes a standard JSON file (`stage`, `name`, `created_at`, `git_commit`, `seed`, `hardware`, `config`, `metrics`) under `results/`. Then `scripts/update_results_md.py` generates `docs/RESULTS.md` directly from those files. Because no models have run in Stage 0, every model metric is explicitly marked **NOT MEASURED**.

4. **Why split dependencies into optional groups in `pyproject.toml` instead of installing everything at once?**
   - *Model answer:* Heavy libraries like `torch`, `torch-geometric`, and `langgraph` take long to download and aren't needed until Stages 7 and 11. Separating `ml`, `graph`, `agent`, `retrieval`, `api`, and `dev` extras lets `make setup` install only the pinned core + dev packages (`pydantic==2.14.4`, `pydantic-settings==2.16.4`, `pytest==9.2.0`, `ruff==0.17.7`, `mypy==2.4.1`) cleanly and fast.

5. **What happens if someone misconfigures the train/validation/test split ratios in YAML?**
   - *Model answer:* `SplitConfig` in `src/fraud_ring/config.py` uses a Pydantic `model_validator` (`validate_sum_is_one`) to enforce that `train_ratio + val_ratio + test_ratio` equals `1.0` (within `1e-6`), and each ratio is strictly between `0` and `1`. Misconfigurations fail immediately at startup rather than silently dropping or duplicating rows later.

6. **How did you handle cross-platform reproducibility when building on Windows?**
   - *Model answer:* Config paths in `configs/default.yaml` use forward slashes (`Path` handles normalization), and `Makefile` checks `OS=Windows_NT` to route Python calls to `.venv\Scripts\python.exe` on Windows vs `.venv/bin/python` on Linux/macOS, while `clean` uses Python's `pathlib`/`shutil` instead of POSIX-only `rm -rf`. On Windows we also installed GNU `make` (`ezwinports.make` 4.4.1) so `make setup`, `make test`, and `make lint` pass directly.

---

## 4. Three Things That Could Silently Go Wrong (and Which Tests Catch Them)

1. **Secret token leaks into `results/*.json` or logs when saving config snapshots**
   - *Silent failure:* If `save_result(..., config=...)` dumps the whole config object including `.env` secrets, credentials could end up in `results/` JSON files or logs.
   - *Test that catches it:* `test_config_masks_secrets` in `tests/test_smoke.py` sets a dummy `KAGGLE_API_TOKEN` via `monkeypatch` and asserts the raw string never appears in `repr(cfg)` or `json.dumps(cfg.to_safe_dict())`.

2. **Broken split proportions or missing config file silently falling back to wrong defaults**
   - *Silent failure:* A typo in `configs/default.yaml` (e.g., ratios summing to `0.90` or a wrong path) could cause later stages to train on corrupted splits or unintended defaults.
   - *Test that catches it:* `test_load_default_config` verifies exact defaults (`seed == 42`, `0.70/0.15/0.15`, etc.), and `test_load_config_validates_split_sum_and_missing_file` proves bad split sums raise `ValueError` and missing YAML files raise `FileNotFoundError`.

3. **Path traversal or malformed schema in `results/*.json` breaking `update_results_md.py`**
   - *Silent failure:* Passing `name="../outside"` to `save_result()` could overwrite files outside `results/`, or missing metadata keys (`git_commit`, `seed`, `hardware`) would break downstream reporting tables.
   - *Test that catches it:* `test_save_result_writes_valid_schema` asserts all 8 schema keys are present and verifies `../escape` raises `ValueError`, while `test_update_results_md_handles_empty_and_populated_dirs` checks both empty `results/` handling and table rendering.
