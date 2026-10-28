
"""Speicherung und Laden von MAS-Benchmark-Ergebnissen."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


RESULTS_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "results"
)


def save_result(result: dict[str, Any]) -> Path:
    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    architecture = result["architecture"]
    run_id = result["run_id"]

    for value in (architecture, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(
                f"Ungültiger Dateinamenbestandteil: {value!r}"
            )

    destination = (
        RESULTS_DIRECTORY / f"{architecture}_{run_id}.json"
    )

    # Erst temporär schreiben, danach atomar ersetzen.
    temporary = destination.with_suffix(".json.tmp")

    try:
        temporary.write_text(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    return destination


def load_results(
    directory: Path = RESULTS_DIRECTORY,
) -> list[dict[str, Any]]:
    if not directory.exists():
        return []

    results = []

    for path in sorted(directory.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            results.append(json.load(handle))

    return results
