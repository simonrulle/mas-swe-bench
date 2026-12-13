# =============================================================================
# KI-TRANSPARENZHINWEIS
# -----------------------------------------------------------------------------
# Dieser Quellcode wurde im Rahmen der Masterarbeit
# "Vergleichende Analyse sequenzieller, hierarchischer und zyklischer
# Multi-Agenten-Architekturen zur automatisierten Code-Reparatur"
# unter Zuhilfenahme generativer KI (ChatGPT, OpenAI, GPT-6 Sol) erstellt
# und/oder überarbeitet.
#
# Die KI wurde zur Unterstützung bei der Codegenerierung, Optimierung,
# Fehleranalyse und Dokumentation eingesetzt.
# Die Verantwortung für die Implementierung, Überprüfung und
# Verwendung des Quellcodes liegt beim Verfasser.
# =============================================================================

"""Run the official SWE-bench evaluation only AFTER an agent run is finished.

Usage from the project root:
    .venv-wsl/bin/python -m benchmark.evaluate_patch \
      --instance-id marshmallow-code__marshmallow-1359 --architecture cyclic

Official test feedback is deliberately NOT routed to any MAS agent.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

from benchmark.communication import can_evaluate_patch, official_result_complete


def _save_json_atomic(path: Path, data: dict) -> None:
    """Update the existing result JSON without risking a partial write."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _get_latest_result(results_dir: Path, instance_id: str, architecture: str) -> Path:
    """Ermittelt die zuletzt geänderte gespeicherte Ergebnis-JSON für eine Aufgabe.

    Sucht anhand von Architektur und Instanz-ID und meldet das Fehlen passender
    Ergebnisdateien ausdrücklich als ``FileNotFoundError``."""
    pattern = f"{architecture}__{instance_id}__*.json"
    matches = list(results_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Keine Ergebnis-JSON für {architecture} / {instance_id} in {results_dir}")
    return max(matches, key=lambda path: path.stat().st_mtime)


def _get_split(result: dict, instance_id: str) -> str:
    """Ermittelt den Datensatz-Split eines gespeicherten Benchmark-Ergebnisses.

    Nutzt bevorzugt die protokollierte Angabe; bei älteren Ergebnissen wird
    der Split über die Zugehörigkeit zur SWE-bench-Instanz rekonstruiert."""
    split = result.get("split") or result.get("dataset_split")
    if split in {"dev", "test"}:
        return split
    # Older versions of benchmark.runner may omit the split.
    from benchmark.dataset import get_instance
    try:
        instance = get_instance(instance_id, "dev")
        if instance is not None:
            return "dev"
    except (KeyError, ValueError, LookupError):
        pass
    # Validate instead of blindly assuming the test split.
    instance = get_instance(instance_id, "test")
    if instance is None:
        raise ValueError(f"Instanz {instance_id} nicht im dev/test-Split gefunden")
    return "test"


def main() -> int:
    """Bewertet einen vorhandenen Patch unabhängig durch den offiziellen Harness.

    Liest die gespeicherte Ergebnis-JSON, erstellt eine Prediction-JSONL, startet
    ``swebench.harness.run_evaluation`` und trägt nur ein gültiges offizielles
    ``resolved`` in die Ergebnisdatei ein. Kein Agent sieht die Harness-Ergebnisse.
    Gibt einen Prozess-Rückgabecode zurück."""
    parser = argparse.ArgumentParser(description="Offizielle SWE-bench-Bewertung eines abgeschlossenen Agentenlaufs")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--architecture", required=True, choices=["sequential", "cyclic", "supervisor"])
    parser.add_argument("--result-json", type=Path, help="Optional: expliziter Ergebnislauf statt des neuesten")
    parser.add_argument("--swebench-python", type=Path, default=Path(".venv-swebench/bin/python"))
    args = parser.parse_args()

    project_root = Path.cwd()
    results_dir = project_root / "results"
    result_path = args.result_json or _get_latest_result(results_dir, args.instance_id, args.architecture)
    result_path = result_path.resolve()
    result = json.loads(result_path.read_text(encoding="utf-8"))

    if result.get("instance_id") != args.instance_id or result.get("architecture") != args.architecture:
        raise ValueError("Instance-ID oder Architektur stimmt nicht mit der Ergebnisdatei überein")
    if official_result_complete(result):
        raise ValueError("Der Lauf wurde bereits offiziell bewertet; keine zweite Evaluation starten")
    if not can_evaluate_patch(result):
        raise ValueError(
            "Offizielle Bewertung nur nach regulärem Abschluss oder Tokenlimit-Abbruch "
            "mit exportiertem Patch; Ausnahme: streng geprüfte Testimport-Reklassifizierung"
        )
    previous_evaluation = result.get("evaluation") or {}
    if (previous_evaluation.get("status") == "evaluated"
            or previous_evaluation.get("official_run_id")
            or previous_evaluation.get("swe_bench_resolved") is not None):
        raise ValueError("Offizielle Evaluation bereits vermerkt; Bericht manuell prüfen")
    patch = result["patch"]

    split = _get_split(result, args.instance_id)
    swebench_python = args.swebench_python.expanduser().absolute()
    if not swebench_python.is_file():
        raise FileNotFoundError(f"SWE-bench-Interpreter fehlt: {swebench_python}")

    evaluation_id = f"mas_eval_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    model_name = f"mas_{args.architecture}_{result.get('model', 'model')}".replace("/", "__")
    evaluation_dir = project_root / "evaluation_predictions"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = evaluation_dir / f"{evaluation_id}.jsonl"
    predictions_path.write_text(json.dumps({
        "instance_id": args.instance_id,
        "model_name_or_path": model_name,
        "model_patch": patch,
    }, ensure_ascii=False) + "\n", encoding="utf-8")

    # Vom Agenten unabhängiger Evaluationsprozess: dieselbe offizielle
    # SWE-bench-Infrastruktur für alle drei Architekturvarianten.
    command = [
        str(swebench_python), "-m", "swebench.harness.run_evaluation",
        "--dataset_name", "princeton-nlp/SWE-bench_Lite",
        "--split", split,
        "--predictions_path", str(predictions_path),
        "--instance_ids", args.instance_id,
        "--max_workers", "1",
        "--cache_level", "instance",
        "--clean", "False",
        "--run_id", evaluation_id,
    ]
    print(f"[OFFIZIELLE EVALUATION] Ergebnis: {result_path}", flush=True)
    print(f"[OFFIZIELLE EVALUATION] Split: {split}", flush=True)
    print(f"[OFFIZIELLE EVALUATION] Lauf-ID: {evaluation_id}", flush=True)
    print("[OFFIZIELLE EVALUATION] Starte Harness – KEIN Agent erhält diese Testausgaben.", flush=True)
    completed = subprocess.run(command, cwd=project_root, check=False)
    if completed.returncode != 0:
        print(f"[FEHLER] SWE-bench-Harness endete mit Exit-Code {completed.returncode}; Original-JSON bleibt unverändert.", file=sys.stderr)
        return completed.returncode or 1

    report_path = (project_root / "logs" / "run_evaluation" / evaluation_id /
                   model_name / args.instance_id / "report.json")
    if not report_path.is_file():
        print(f"[FEHLER] Instanzbericht fehlt: {report_path}. Kein Reparaturerfolg eingetragen.", file=sys.stderr)
        return 2

    report = json.loads(report_path.read_text(encoding="utf-8"))
    instance_report = report.get(args.instance_id, {})
    resolved = instance_report.get("resolved")
    if not isinstance(resolved, bool):
        print("[FEHLER] Instanzbericht enthält keinen booleschen resolved-Wert.", file=sys.stderr)
        return 2

    # H1: Nur der boolesche Harness-Wert bestimmt den Reparaturerfolg.
    # Ein vorheriger Tokenlimit-Abbruch bleibt im Laufstatus erhalten.
    result.setdefault("evaluation", {})["swe_bench_resolved"] = resolved
    result.setdefault("metrics", {})["repair_success"] = resolved
    result["evaluation"]["status"] = "evaluated"
    result["evaluation"]["official_evaluation_condition"] = (
        "last_patch_after_token_budget_abort"
        if result.get("termination_reason") == "token_limit_reached"
        else "after_generated_test_dependency_recovery"
        if result.get("run_status") == "error"
        else "regular_agent_completion"
    )
    # run_status='aborted' / termination_reason='token_limit_reached' bleiben erhalten.
    result["evaluation"]["official_run_id"] = evaluation_id
    result["evaluation"]["official_report_path"] = str(report_path.relative_to(project_root))
    _save_json_atomic(result_path, result)
    print(f"[OFFIZIELLE EVALUATION] SWE-bench resolved: {resolved}")
    print(f"[OFFIZIELLE EVALUATION] Ergebnis-JSON aktualisiert: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
