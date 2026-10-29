"""Exportiert einen MAS-Benchmark-Lauf als SWE-bench-Prediction-JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def export_prediction(result_path: Path, output_path: Path) -> dict[str, str]:
    result = json.loads(result_path.read_text(encoding="utf-8"))

    instance_id = result.get("instance_id", "")
    patch = result.get("patch", "")

    if not instance_id or instance_id == "local-calculator":
        raise ValueError("Die Ergebnisdatei enthält keine SWE-bench-Instanz.")

    if not isinstance(patch, str) or not patch.strip():
        raise ValueError("Kein Patch vorhanden; keine Prediction exportiert.")

    if not patch.lstrip().startswith("diff --git "):
        raise ValueError("Der gespeicherte Patch sieht nicht wie ein Git-Diff aus.")

    # Sicherstellen, dass der Git-Diff mit einem Zeilenumbruch endet.
    if not patch.endswith("\n"):
        patch += "\n"

    prediction = {
        "instance_id": instance_id,
        "model_name_or_path": f"mas-{result['architecture']}",
        "model_patch": patch,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(prediction, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prediction = export_prediction(args.result, args.output)
    print(f"Exportiert: {args.output}")
    print(f"Instanz: {prediction['instance_id']}")
    print(f"Modellkennung: {prediction['model_name_or_path']}")
    print(f"Patch-Zeichen: {len(prediction['model_patch'])}")


if __name__ == "__main__":
    main()
