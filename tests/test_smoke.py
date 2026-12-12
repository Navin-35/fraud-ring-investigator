"""Stage 0 smoke and unit tests."""

from __future__ import annotations

import importlib
import json
import random
import sys
from pathlib import Path

import pytest

from fraud_ring.config import load_config
from fraud_ring.utils.logging import get_logger
from fraud_ring.utils.results import save_result
from fraud_ring.utils.seed import set_seed


def test_package_and_subpackage_imports() -> None:
    """All core subpackages under fraud_ring should be importable."""
    root = importlib.import_module("fraud_ring")
    assert root is not None

    subpackages = (
        "data",
        "features",
        "models",
        "graph_store",
        "retrieval",
        "agent",
        "api",
        "pipeline",
        "evaluation",
        "utils",
    )
    for subpkg in subpackages:
        mod = importlib.import_module(f"fraud_ring.{subpkg}")
        assert mod is not None


def test_load_default_config() -> None:
    """Default YAML config loads with expected reproducible parameters."""
    cfg = load_config(Path("configs/default.yaml"), env_file=None)
    assert cfg.seed == 42
    assert cfg.split.train_ratio == pytest.approx(0.70)
    assert cfg.split.val_ratio == pytest.approx(0.15)
    assert cfg.split.test_ratio == pytest.approx(0.15)
    assert cfg.cascade.target_fpr == pytest.approx(0.01)
    assert cfg.cascade.tier2_fraction == pytest.approx(0.05)
    assert cfg.cascade.tier3_fraction == pytest.approx(0.01)
    assert cfg.graph.hub_cap_percentile == pytest.approx(99.5)


def test_load_config_validates_split_sum_and_missing_file(tmp_path: Path) -> None:
    """Invalid split ratios and missing YAML files raise explicit errors."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "seed: 42\nsplit:\n  train_ratio: 0.5\n  val_ratio: 0.2\n  test_ratio: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(bad_yaml, env_file=None)

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml", env_file=None)


def test_config_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment tokens must never appear in repr or safe dict exports."""
    secret_token = "kgat_synthetic_test_token_do_not_leak"
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret_token)

    cfg = load_config(Path("configs/default.yaml"), env_file=None)
    assert cfg.env.kaggle_api_token is not None
    assert cfg.env.kaggle_api_token.get_secret_value() == secret_token
    assert secret_token not in repr(cfg)
    assert secret_token not in json.dumps(cfg.to_safe_dict())


def test_set_seed_is_deterministic() -> None:
    """Calling set_seed with the same integer reproduces identical random draws."""
    set_seed(42)
    first_draw = [random.random() for _ in range(5)]

    set_seed(42)
    second_draw = [random.random() for _ in range(5)]

    assert first_draw == second_draw

    with pytest.raises(ValueError, match="non-negative"):
        set_seed(-1)


def test_get_logger_no_duplicate_handlers() -> None:
    """Repeated get_logger calls reuse the single configured stream handler."""
    logger_name = "fraud_ring.smoke_test_logger"
    logger_a = get_logger(logger_name, level="INFO")
    logger_b = get_logger(logger_name, level="DEBUG")

    assert logger_a is logger_b
    assert len(logger_a.handlers) == 1

    with pytest.raises(ValueError, match="Unsupported log level"):
        get_logger(logger_name, level="NOT_A_LEVEL")


def test_save_result_writes_valid_schema(tmp_path: Path) -> None:
    """save_result writes JSON matching ROADMAP Section 4.8 without missing keys."""
    out_path = save_result(
        name="smoke_metric",
        stage=0,
        metrics={"checks_passed": 1},
        config={"seed": 42},
        seed=42,
        results_dir=tmp_path,
    )
    assert out_path.is_file()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    expected_keys = {
        "stage",
        "name",
        "created_at",
        "git_commit",
        "seed",
        "hardware",
        "config",
        "metrics",
    }
    assert expected_keys.issubset(data.keys())
    assert data["stage"] == 0
    assert data["name"] == "smoke_metric"
    assert data["seed"] == 42
    assert set(data["hardware"].keys()) == {"cpu", "ram_gb", "gpu"}
    assert data["metrics"] == {"checks_passed": 1}

    with pytest.raises(ValueError, match="Invalid result name"):
        save_result(name="../escape", stage=0, metrics={}, results_dir=tmp_path)


def test_update_results_md_handles_empty_and_populated_dirs(tmp_path: Path) -> None:
    """Results report generator handles empty dirs and renders metrics tables."""
    scripts_dir = Path("scripts").resolve()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    update_mod = importlib.import_module("update_results_md")

    empty_results = tmp_path / "empty_results"
    empty_results.mkdir()
    empty_md = tmp_path / "EMPTY_RESULTS.md"
    update_mod.update_results_md(results_dir=empty_results, output_path=empty_md)
    assert "No measured results yet" in empty_md.read_text(encoding="utf-8")

    pop_results = tmp_path / "pop_results"
    save_result(
        name="synthetic_eval",
        stage=1,
        metrics={"rows": 100, "nested": {"rate": 0.25}},
        results_dir=pop_results,
    )
    pop_md = tmp_path / "RESULTS.md"
    update_mod.update_results_md(results_dir=pop_results, output_path=pop_md)
    rendered = pop_md.read_text(encoding="utf-8")
    assert "| 1 | synthetic_eval | `nested.rate` | 0.25 | `synthetic_eval.json` |" in rendered
    assert "| 1 | synthetic_eval | `rows` | 100 | `synthetic_eval.json` |" in rendered
