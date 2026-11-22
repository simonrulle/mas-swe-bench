"""Speicherung: eine JSON-Datei je Benchmark-Durchlauf direkt unter results/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


RESULTS_DIRECTORY = Path(__file__).resolve().parents[1] / "results"
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_.-]+")


def save_result(result: dict[str, Any]) -> Path:
    """Speichert den gesamten Durchlauf einschließlich Patch in einer JSON-Datei."""
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    architecture = result["architecture"]
    instance_id = result["instance_id"]
    run_id = result["run_id"]
    for component in (architecture, instance_id, run_id):
        if not isinstance(component, str) or not _SAFE_COMPONENT.fullmatch(component):
            raise ValueError(f"Ungültiger Dateinamenbestandteil: {component!r}")

    destination = RESULTS_DIRECTORY / f"{architecture}__{instance_id}__{run_id}.json"
    temporary = destination.with_suffix(".json.tmp")
    try:
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    return destination


def load_results(directory: Path = RESULTS_DIRECTORY) -> list[dict[str, Any]]:
    """Liest einzelne JSON-Dateien direkt aus results/ (auch ältere Dateien)."""
    if not directory.exists():
        return []
    results: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            results.append(json.load(handle))
    return results
