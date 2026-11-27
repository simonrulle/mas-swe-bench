"""Retrospektive Korrektur eines falsch klassifizierten Testimportfehlers.

Weder LLM- noch Docker- noch SWE-bench-Aufrufe; die vorhandene Patchantwort
bleibt unverändert. Standard: Dry-Run. --apply erzeugt zuerst ein Backup.

Nur erlaubt fuer abgeschlossene, irrtuemlich als Infrastrukturfehler
markierte Runs mit eindeutiger Abschlussentscheidung.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from benchmark.review_integrity import classify_review_execution

POLICY = "generated-direct-import-failure-classification-v1"


def reclassify_run(source: dict) -> dict:
    if (source.get("run_status") != "error"
            or source.get("termination_reason") != "review_test_infrastructure_error"):
        raise ValueError("Nur den spezifischen falsch klassifizierten Infrastrukturabbruch behandeln")
    evaluation = source.get("evaluation") or {}
    state = {
        "review_status": evaluation.get("review_status"),
        "test_status": evaluation.get("test_status"),
        "review_test_evidence": evaluation.get("review_test_evidence") or {},
    }
    if classify_review_execution(state) != "test_plan_invalid":
        raise ValueError("Fehler ist kein nachweisbarer generierter Importfehler")
    if evaluation.get("review_execution_integrity") != "infrastructure_unavailable":
        raise ValueError("Urspruengliche Klassifikation stimmt nicht")
    if not source.get("patch", "").strip():
        raise ValueError("Keine Patchantwort vorhanden")
    if (evaluation.get("status") != "not_evaluated"
            or evaluation.get("swe_bench_resolved") is not None):
        raise ValueError("Offizielle Evaluation wurde bereits begonnen oder abgeschlossen")
    events = (source.get("communication_log") or {}).get("events") or []
    if not events:
        raise ValueError("Abschlussentscheidung fehlt")
    end = events[-1]
    if not (end.get("agent") == "supervisor" and end.get("next_agent") == "FINISH"
            and evaluation.get("review_status") == "accepted"):
        raise ValueError("Nur einen belegten Supervisor-Abschluss mit akzeptiertem Patch rekonstruieren")
    output = dict(source)
    output["evaluation"] = dict(evaluation)
    output["run_status"] = "completed"
    output["termination_reason"] = "review_accepted"
    output["error"] = None
    output["evaluation"]["review_execution_integrity"] = "test_plan_invalid"
    output["posthoc_classification_correction"] = {
        "policy": POLICY,
        "original_run_status": source["run_status"],
        "original_termination_reason": source["termination_reason"],
        "original_execution_integrity": evaluation["review_execution_integrity"],
        "reason": "Vom Tester-Agenten generierter direkter Import einer nicht vorhandenen Klasse; kein Docker-Ausfall",
        "no_additional_model_or_agent_execution": True,
    }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Nach Dry-Run geprueft anwenden, Original sichern")
    args = parser.parse_args()
    path = args.result_json.resolve(strict=True)
    original = json.loads(path.read_text(encoding="utf-8"))
    revised = reclassify_run(original)
    print("[DIAGNOSE] Instanz:", original["instance_id"])
    print("[DIAGNOSE] Architektur:", original["architecture"])
    print("[DIAGNOSE] Bisher:", original["run_status"], original["termination_reason"])
    print("[DIAGNOSE] Korrigiert:", revised["run_status"], revised["termination_reason"])
    print("[DIAGNOSE] Tester-Evidenz bleibt:", revised["evaluation"]["test_status"],
          "(keine positiven Verhaltenstests nachgewiesen)")
    if not args.apply:
        print("[DRY-RUN] Keine Datei veraendert. Fuer Anwendung: --apply")
        return 0
    # Sicherung in results/Reklassifizierung, NICHT in results/*.json bzw. Archiv.
    backup_dir = path.parent / "Reklassifizierung"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / (path.stem + ".original.json")
    with backup.open("x", encoding="utf-8") as stream:
        json.dump(original, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.stem + ".", suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(revised, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print("[SICHERUNG] Original:", backup)
    print("[AKTUALISIERT]", path)
    print("[HINWEIS] Offizielle Evaluation separat starten; noch nicht ausgewertet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
