"""Generate docs/RESULTS.md directly from results/*.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    """Flatten nested metric dictionaries into dotted (key, formatted_value) pairs."""
    rows: list[tuple[str, str]] = []
    for key in sorted(metrics):
        value = metrics[key]
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(_flatten_metrics(value, prefix=full_key))
        elif isinstance(value, float):
            rows.append((full_key, f"{value:.6g}"))
        elif value is None:
            rows.append((full_key, "null"))
        else:
            rows.append((full_key, str(value)))
    return rows


def generate_results_markdown(results_dir: Path) -> str:
    """Build Markdown table content from all JSON files in ``results_dir``."""
    lines = [
        "# Measured Results",
        "",
        "All metrics below are generated automatically from `results/*.json`.",
        "Do not edit numbers by hand.",
        "",
    ]

    json_files = sorted(results_dir.glob("*.json")) if results_dir.exists() else []
    parsed_entries: list[tuple[int, str, Path, dict[str, Any]]] = []
    for path in json_files:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            continue
        stage = int(data.get("stage", 0))
        name = str(data.get("name", path.stem))
        parsed_entries.append((stage, name, path, data))

    parsed_entries.sort(key=lambda item: (item[0], item[1], item[2].name))

    table_rows: list[str] = []
    for stage, name, path, data in parsed_entries:
        metrics = data.get("metrics", {})
        if not isinstance(metrics, dict) or not metrics:
            table_rows.append(f"| {stage} | {name} | (none) | NOT MEASURED | `{path.name}` |")
            continue
        for metric_name, metric_value in _flatten_metrics(metrics):
            table_rows.append(
                f"| {stage} | {name} | `{metric_name}` | {metric_value} | `{path.name}` |"
            )

    if not table_rows:
        lines.append("No measured results yet (`results/*.json` is empty).")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| Stage | Name | Metric | Value | Source File |",
            "|---|---|---|---|---|",
            *table_rows,
            "",
        ]
    )
    return "\n".join(lines)


def update_results_md(
    results_dir: Path = Path("results"),
    output_path: Path = Path("docs/RESULTS.md"),
) -> Path:
    """Write the Markdown ledger generated from ``results_dir`` to ``output_path``."""
    content = generate_results_markdown(results_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to refresh docs/RESULTS.md."""
    parser = argparse.ArgumentParser(description="Refresh docs/RESULTS.md from results/*.json.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("docs/RESULTS.md"))
    args = parser.parse_args(argv)
    update_results_md(results_dir=args.results_dir, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
