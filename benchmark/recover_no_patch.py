"""Einen bestehenden wertbaren Lauf ohne Patch klassifizieren und archivieren.

Keine Modell- oder Docker-Aufrufe. Standardmäßig nur Diagnose.

Beispiel:
    python -m benchmark.recover_no_patch --result-json results/sequential__...json
    python -m benchmark.recover_no_patch --result-json results/sequential__...json --apply
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from benchmark.communication import classify_no_patch_result, no_patch_result_eligible
from benchmark.evaluate_patch import _save_json_atomic
from benchmark.results import RESULTS_DIRECTORY, archive_result


def recover(path: Path, *, apply: bool = False) -> Path | None:
    source = path.resolve(strict=True)
    if source.parent != RESULTS_DIRECTORY.resolve() or source.suffix != ".json":
        raise ValueError(f"Nur eine aktive Ergebnis-JSON direkt in results/ ist zulässig: {source}")
    result = json.loads(source.read_text(encoding="utf-8"))
    expected_filename = f"{result.get('architecture')}__{result.get('instance_id')}__{result.get('run_id')}.json"
    if source.name != expected_filename:
        raise ValueError(f"Dateiname und Ergebnis-Metadaten widersprechen sich: {source.name}")
    if result.get("split") not in {"test", "dev"}:
        raise ValueError("Ungültiger oder fehlender Split in Ergebnis-JSON")
    if not no_patch_result_eligible(result):
        raise ValueError("Kein geeigneter abgeschlossener No-Patch-Lauf; Daten unverändert")

    print(f"[NO-PATCH] {result['architecture']} / {result['instance_id']}")
    print(f"[NO-PATCH] Status: {result['run_status']} / {result.get('termination_reason')}")
    print(f"[NO-PATCH] Tokens: {result.get('metrics', {}).get('total_tokens')}; "
          f"Modellaufrufe: {result.get('metrics', {}).get('model_calls')}")
    print("[NO-PATCH] Kein offizielles resolved; Erfolgsquote: false (kein Patch eingereicht)")
    if not apply:
        print("[VORSCHAU] Keine Dateien verändert; mit --apply sichern, klassifizieren und archivieren.")
        return None

    audit_dir = RESULTS_DIRECTORY / "Audit" / "NoPatch"
    audit_dir.mkdir(parents=True, exist_ok=True)
    backup = audit_dir / source.name
    if backup.exists():
        raise FileExistsError(f"Vorhandenes Audit-Original wird nicht überschrieben: {backup}")
    shutil.copy2(source, backup)
    if not classify_no_patch_result(result):
        raise ValueError("Klassifikation fehlgeschlagen; Original ist im Audit gesichert")
    _save_json_atomic(source, result)
    archived = archive_result(source, dev=(result["split"] == "dev"))
    print(f"[AUDIT] Unverändertes Original: {backup}")
    print(f"[ARCHIV] {archived}")
    return archived


def main() -> int:
    parser = argparse.ArgumentParser(description="Wertbaren Lauf ohne Patch nachklassifizieren; kein LLM/Harness")
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Ohne Option nur prüfen")
    args = parser.parse_args()
    recover(args.result_json, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
