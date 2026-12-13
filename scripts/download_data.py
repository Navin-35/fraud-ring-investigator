"""Download IEEE-CIS Fraud Detection training files from Kaggle."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from fraud_ring.config import AppConfig, load_config
from fraud_ring.utils.logging import get_logger

COMPETITION_NAME = "ieee-fraud-detection"
REQUIRED_FILES = ("train_transaction.csv", "train_identity.csv")

logger = get_logger(__name__)


def _apply_kaggle_env(cfg: AppConfig) -> None:
    """Populate KAGGLE_API_TOKEN from config if not already set in environment."""
    token = cfg.env.kaggle_api_token
    if token is not None and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = token.get_secret_value()


def has_kaggle_credentials(cfg: AppConfig) -> bool:
    """Return True if Kaggle token or legacy/file credentials are available."""
    if cfg.env.kaggle_api_token is not None or os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_dir = Path.home() / ".kaggle"
    return (kaggle_dir / "access_token").is_file() or (kaggle_dir / "kaggle.json").is_file()


def _missing_files(raw_dir: Path, force: bool) -> list[str]:
    """Return list of required files that are absent or empty (or all if force)."""
    if force:
        return list(REQUIRED_FILES)
    missing: list[str] = []
    for filename in REQUIRED_FILES:
        file_path = raw_dir / filename
        if not file_path.is_file() or file_path.stat().st_size == 0:
            missing.append(filename)
    return missing


def download_ieee_cis(cfg: AppConfig, force: bool = False) -> list[Path]:
    """Download train_transaction.csv and train_identity.csv into raw_dir if missing.

    Args:
        cfg: Application configuration containing paths and environment settings.
        force: Re-download even if files already exist locally.

    Returns:
        List of paths to the required CSV files.
    """
    raw_dir = cfg.paths.raw_data
    raw_dir.mkdir(parents=True, exist_ok=True)
    to_download = _missing_files(raw_dir, force=force)

    if not to_download:
        logger.info("Raw IEEE-CIS training files already exist in %s; skipping download.", raw_dir)
        return [raw_dir / name for name in REQUIRED_FILES]

    _apply_kaggle_env(cfg)
    if not has_kaggle_credentials(cfg):
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_API_TOKEN in .env "
            "(create a token at https://www.kaggle.com/settings/api) and accept the "
            f"'{COMPETITION_NAME}' competition rules before running download."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit as exc:
        raise RuntimeError(
            "Kaggle authentication failed. Verify KAGGLE_API_TOKEN in .env is valid."
        ) from exc

    for filename in to_download:
        logger.info("Downloading %s from competition '%s'...", filename, COMPETITION_NAME)
        try:
            api.competition_download_file(
                competition=COMPETITION_NAME,
                file_name=filename,
                path=str(raw_dir),
                force=force,
                quiet=False,
                unzip=True,
            )
        except Exception as exc:
            message = str(exc)
            if "403" in message or "Forbidden" in message:
                raise RuntimeError(
                    f"Kaggle returned 403 Forbidden for '{COMPETITION_NAME}'. "
                    "Open the competition page on Kaggle, click 'Join Competition' / "
                    "'I Understand and Accept' on the rules, and verify phone verification."
                ) from exc
            if "401" in message or "Unauthorized" in message:
                raise RuntimeError(
                    "Kaggle returned 401 Unauthorized. Check your KAGGLE_API_TOKEN in .env."
                ) from exc
            raise RuntimeError(
                f"Failed to download {filename} from Kaggle ({type(exc).__name__})."
            ) from exc

        expected_path = raw_dir / filename
        if not expected_path.is_file() or expected_path.stat().st_size == 0:
            raise RuntimeError(f"Expected file was not created after download: {expected_path}")

    return [raw_dir / name for name in REQUIRED_FILES]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for downloading IEEE-CIS raw training CSVs."""
    parser = argparse.ArgumentParser(description="Download IEEE-CIS training CSVs from Kaggle.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config)
    try:
        paths = download_ieee_cis(cfg, force=args.force)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    for path in paths:
        logger.info("Ready: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
