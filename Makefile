.PHONY: setup test lint format clean data features tier1 latency

ifeq ($(OS),Windows_NT)
    PYTHON := .venv\Scripts\python.exe
    SYS_PYTHON := python
    CREATE_VENV := if not exist .venv $(SYS_PYTHON) -m venv .venv
else
    PYTHON := .venv/bin/python
    SYS_PYTHON := python3
    CREATE_VENV := test -d .venv || $(SYS_PYTHON) -m venv .venv
endif

setup:
	$(CREATE_VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev,data,tier1]"

data:
	$(PYTHON) scripts/download_data.py
	$(PYTHON) -m fraud_ring.data.split
	$(PYTHON) scripts/eda_report.py
	$(PYTHON) scripts/update_results_md.py

features:
	$(PYTHON) scripts/build_features.py
	$(PYTHON) scripts/update_results_md.py

tier1:
	$(PYTHON) scripts/train_tier1.py
	$(PYTHON) scripts/update_results_md.py

latency:
	$(PYTHON) scripts/benchmark_latency.py
	$(PYTHON) scripts/update_results_md.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src

format:
	$(PYTHON) -m ruff format src tests scripts
	$(PYTHON) -m ruff check --fix src tests scripts

clean:
	$(SYS_PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('.pytest_cache', '.mypy_cache', '.ruff_cache', 'build', 'dist', '*.egg-info', '**/__pycache__') for p in pathlib.Path('.').glob(pat)]"
