"""Recover an already finished agent run whose generated review tests tried to
import an optional package absent from the unchanged historical Docker image.

Dry-run by default. Does not invoke LLM, test replay or official SWE-bench.
Preserves run_status=error, original termination/error and all agent metrics.
With --apply, a byte-identical original is saved to results/Audit/ReviewDeps/;
the resulting JSON must be evaluated using benchmark.evaluate_patch and archived.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from benchmark.evaluate_patch import _save_json_atomic
from benchmark.results import RESULTS_DIRECTORY
from benchmark.review_integrity import (
    CLASSIFICATION_POLICY_VERSION, classify_review_execution,
    generated_test_missing_dependencies,
)
from benchmark.communication import review_dependency_recovery_valid


def reclassify(result: dict, *, original_sha256: str) -> dict:
    evaluation = result.get("evaluation") or {}
    metrics = result.get("metrics") or {}
    if (result.get("run_status") != "error"
            or result.get("termination_reason") != "review_test_infrastructure_error"
            or result.get("split") not in ("test", "dev")
            or evaluation.get("review_execution_integrity") != "infrastructure_unavailable"
            or evaluation.get("status") != "not_evaluated"
            or evaluation.get("swe_bench_resolved") is not None
            or evaluation.get("official_run_id") or evaluation.get("official_report_path")
            or metrics.get("repair_success") is not None
            or evaluation.get("patch_applicable") is not True
            or evaluation.get("review_status") != "accepted"
            or not isinstance(result.get("patch"), str)
            or not result["patch"].startswith("diff --git ")
            or not isinstance(original_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", original_sha256)):
        raise ValueError("Kein geeigneter, noch nicht offiziell bewerteter Review-Abhängigkeitsfehler")

    evidence = evaluation.get("review_test_evidence") or {}
    stored = evidence.get("generated_tests") or []
    if not isinstance(stored, list) or not stored:
        raise ValueError("Generierte Tests fehlen")
    for item in stored:
        code = item.get("code") if isinstance(item, dict) else None
        if (not isinstance(code, str)
                or hashlib.sha256(code.encode("utf-8")).hexdigest() != item.get("sha256")):
            raise ValueError("Gespeicherte Testquellen oder SHA256 stimmen nicht überein")
    state = {"review_status": evaluation.get("review_status"),
             "test_status": evaluation.get("test_status"),
             "review_test_evidence": evidence}
    if classify_review_execution(state) != "test_dependency_unavailable":
        raise ValueError("Nicht ausschließlich fehlende direkte Testimports: Technischer Fehler bleibt bestehen")
    dependencies = generated_test_missing_dependencies(evidence, evidence.get("cases") or [])
    if not dependencies:
        raise ValueError("Abhängigkeitsnachweis fehlt")

    updated = dict(result)
    updated_eval = dict(evaluation)
    updated["evaluation"] = updated_eval
    updated_eval["review_execution_integrity"] = "test_dependency_unavailable"
    updated_eval["review_execution_classification_policy_version"] = CLASSIFICATION_POLICY_VERSION
    updated_eval["review_dependency_recovery"] = {
        "policy_version": CLASSIFICATION_POLICY_VERSION,
        "original_result_sha256": original_sha256,
        "original_run_status": result["run_status"],
        "original_termination_reason": result["termination_reason"],
        "original_execution_integrity": evaluation["review_execution_integrity"],
        "missing_direct_test_dependencies": list(dependencies),
        "no_additional_model_or_agent_execution": True,
    }
    if not review_dependency_recovery_valid(updated):
        raise ValueError("Agentenabschluss nicht nachgewiesen; keine Nachklassifizierung")
    return updated


def recover(path: Path, *, apply: bool = False) -> Path | None:
    source = path.resolve(strict=True)
    if source.parent != RESULTS_DIRECTORY.resolve() or source.suffix != ".json":
        raise ValueError("Nur aktive Ergebnis-JSON direkt in results/ ist zulässig")
    content = source.read_bytes()
    data = json.loads(content)
    name = f"{data.get('architecture')}__{data.get('instance_id')}__{data.get('run_id')}.json"
    if source.name != name:
        raise ValueError("Dateiname und Laufmetadaten passen nicht zusammen")
    revised = reclassify(data, original_sha256=hashlib.sha256(content).hexdigest())
    print(f"[REVIEW-DEPENDENCY] {data['architecture']} / {data['instance_id']}")
    print(f"[URSACHE] Fehlende direkte Testimports: "
          f"{revised['evaluation']['review_dependency_recovery']['missing_direct_test_dependencies']}")
    print(f"[STATUS] {data['run_status']} / {data['termination_reason']} bleiben unverändert")
    print("[EVIDENZ] Kein Verhaltenstest verifiziert. Offizielles resolved: weiterhin null")
    if not apply:
        print("[DRY-RUN] Keine Änderung. Für Audit und Freigabe: --apply")
        return None
    audit_dir = RESULTS_DIRECTORY / "Audit" / "ReviewDeps"
    audit_dir.mkdir(parents=True, exist_ok=True)
    backup = audit_dir / source.name
    if backup.exists():
        raise FileExistsError(f"Vorhandene Audit-Kopie wird nicht überschrieben: {backup}")
    # Copy exact original bytes, not JSON reserialization.
    shutil.copy2(source, backup)
    if hashlib.sha256(backup.read_bytes()).hexdigest() != hashlib.sha256(content).hexdigest():
        raise RuntimeError("Originalbackup stimmt nicht mit Quelldatei überein")
    _save_json_atomic(source, revised)
    print(f"[AUDIT] Original gesichert: {backup}")
    print(f"[KLASSIFIZIERT] {source}")
    print("[NÄCHSTER SCHRITT] Offizielle unabhängige SWE-bench-Evaluation starten, danach archivieren")
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    recover(args.result_json, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
