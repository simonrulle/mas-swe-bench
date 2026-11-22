"""Vorabmessung und Vergleich originaler Repository-Tests, OHNE SWE-bench-Testpatches.

Eine Baseline erfasst die Ergebnisse der *unveränderten* Repository-Tests
auf dem unveränderten Basis-Commit. Aus der bloßen Existenz eines bestehenden
Fehlers folgt nicht, dass der Patch erfolgreich ist; dafür wird zusätzlich
die eigene Issue-Reproduktion und abschließend SWE-bench benötigt.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from xml.etree import ElementTree as ET

BASELINE_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "logs" / "internal_baselines"


def case_results(junit_xml: bytes) -> dict[str, dict[str, str]]:
    """Liest die einzelnen pytest-Testresultate aus einem JUnit-XML-Dokument.

    Doppelte/fehlende Test-IDs und unvollständige XML-Dateien sind ungültig:
    Diese dürfen niemals einen scheinbaren Erfolg erzeugen.
    """
    root = ET.fromstring(junit_xml)
    if root.tag not in ("testsuite", "testsuites"):
        raise ValueError("Kein JUnit-XML-Testbericht")
    cases: dict[str, dict[str, str]] = {}
    for element in root.iter("testcase"):
        classname = element.get("classname", "")
        name = element.get("name", "")
        file = element.get("file", "")
        if not name:
            raise ValueError("JUnit-Testfall ohne Namen")
        # Klassenname enthält bei pytest üblicherweise den Modulpfad.
        # Der Dateipfad hilft bei mehrfach verwendeten Class-/Testnamen.
        key = "::".join(part for part in (file, classname, name) if part)
        if key in cases:
            raise ValueError(f"Doppelte JUnit-Test-ID: {key}")
        failure = element.find("failure")
        error = element.find("error")
        skipped = element.find("skipped")
        if failure is not None or error is not None:
            problem = failure if failure is not None else error
            assert problem is not None
            kind = "failure" if failure is not None else "error"
            # Die erste Fehlerzeile ist stabiler als vollständige Stack-Traces,
            # enthält aber genug Information, um veränderte Fehler zu erkennen.
            message = str(problem.get("message") or "").strip()
            if not message:
                text_lines = (problem.text or "").splitlines()
                message = next((line.strip() for line in text_lines if line.strip()), "(keine Fehlermeldung)")
            cases[key] = {"status": "failed", "failure_kind": kind, "message": message[:1000]}
        elif skipped is not None:
            cases[key] = {"status": "skipped"}
        else:
            cases[key] = {"status": "passed"}
    if not cases:
        raise ValueError("JUnit-XML enthält keine Testfälle")
    # Pytest gibt Sammelfehler als errors im Suite-Attribut an; Testabdeckung
    # ist dann ggf. nicht vollständig und eine Vergleichsfreigabe unsicher.
    recorded_errors = sum(1 for element in root.iter("testcase") if element.find("error") is not None)
    suite_errors = [int(suite.get("errors", "0")) for suite in root.iter("testsuite")]
    # Setup-/Teardown-Fehler einzelner Tests können als reguläre Fehler
    # verglichen werden. Zusätzliche Suite-/Collection-Fehler ohne Test-ID
    # lassen dagegen keinen vollständigen Vergleich zu.
    if suite_errors and max(suite_errors) > recorded_errors:
        raise ValueError("Nicht zuordenbare Collection-/Suite-Fehler in JUnit-XML")
    return cases


def compare_cases(
    baseline: Mapping[str, Mapping[str, str]],
    current: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Konservativer Vergleich: neue, verschwundene oder veränderte Fehler blockieren."""
    existing_failures = sorted(key for key, case in baseline.items() if case["status"] == "failed")
    still_failing = []
    newly_failing = []
    changed_failures = []
    missing = []
    newly_skipped = []
    repaired = []

    for name, before in baseline.items():
        after = current.get(name)
        if after is None:
            missing.append(name)
        elif after["status"] == "skipped":
            if before["status"] != "skipped":
                newly_skipped.append(name)
        elif after["status"] == "failed":
            if before["status"] != "failed":
                newly_failing.append(name)
            elif (before.get("failure_kind"), before.get("message")) != (
                after.get("failure_kind"), after.get("message")
            ):
                changed_failures.append(name)
            else:
                still_failing.append(name)
        elif before["status"] == "failed":
            repaired.append(name)

    for name in current.keys() - baseline.keys():
        if current[name]["status"] == "failed":
            newly_failing.append(name)

    new_tests = sorted(current.keys() - baseline.keys())
    regression_names = sorted(set(newly_failing + changed_failures + missing + newly_skipped))
    return {
        "no_new_regressions": not regression_names,
        "baseline_test_count": len(baseline),
        "current_test_count": len(current),
        "baseline_failed_count": len(existing_failures),
        "still_failing_count": len(still_failing),
        "new_failures": sorted(newly_failing),
        "changed_failures": sorted(changed_failures),
        "missing_tests": sorted(missing),
        "newly_skipped": sorted(newly_skipped),
        "repaired_baseline_failures": sorted(repaired),
        "new_test_ids": new_tests,
    }


def format_comparison(comparison: Mapping[str, Any]) -> str:
    lines = [
        "=== VERGLEICH MIT UNVERÄNDERTEM BASIS-COMMIT ===",
        f"Vorher erfasste Tests: {comparison['baseline_test_count']}",
        f"Nach Patch erfasste Tests: {comparison['current_test_count']}",
        f"Bereits auf dem Basis-Commit fehlgeschlagen: {comparison['baseline_failed_count']}",
        f"Davon unverändert fehlgeschlagen: {comparison['still_failing_count']}",
        f"Keine neuen Regressionen: {comparison['no_new_regressions']}",
    ]
    for field, label in (
        ("new_failures", "Neue Testfehler"),
        ("changed_failures", "Veränderte bestehende Testfehler"),
        ("missing_tests", "Nicht mehr ausgeführte Tests"),
        ("newly_skipped", "Neu übersprungene Tests"),
        ("repaired_baseline_failures", "Behobene bestehende Testfehler"),
    ):
        items = comparison[field]
        if items:
            lines.append(f"{label} ({len(items)}): " + ", ".join(items[:25]))
    if comparison["baseline_failed_count"]:
        lines.append(
            "HINWEIS: Die Repository-Tests sind nicht vollständig grün. "
            "'Keine neuen Regressionen' bedeutet nur, dass gegenüber der "
            "Baseline keine zusätzlichen oder veränderten Fehler erkannt wurden."
        )
    return "\n".join(lines)


def _identity(instance_id: str, base_commit: str, config: Mapping[str, str], image_id: str) -> dict[str, Any]:
    from core.internal_test_service import HTTPBIN_IMAGE
    return {
        "schema_version": BASELINE_VERSION,
        "instance_id": instance_id,
        "base_commit": base_commit,
        "tests": config["tests"],
        "image_id": image_id,
        "service": config.get("service", "none"),
        "service_image": HTTPBIN_IMAGE if config.get("service") == "httpbin" else None,
        "pytest_options": "-q --junitxml (without --maxfail)",
    }


def _fingerprint(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def read_baseline(path: str | Path, instance_id: str | None = None) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_relative_to(BASELINE_DIR.resolve()):
        raise ValueError("Baseline-Pfad muss im internen Baseline-Verzeichnis liegen")
    result = json.loads(path.read_text(encoding="utf-8"))
    if instance_id is not None and result["identity"]["instance_id"] != instance_id:
        raise ValueError("Baseline gehört zu einer anderen Instanz")
    if result.get("fingerprint") != _fingerprint(result["identity"]):
        raise ValueError("Baseline-Konfiguration ungültig")
    if not isinstance(result.get("cases"), dict) or not result["cases"]:
        raise ValueError("Baseline-Testfälle fehlen")
    actual_hash = hashlib.sha256(json.dumps(result["cases"], sort_keys=True).encode("utf-8")).hexdigest()
    if actual_hash != result.get("cases_sha256"):
        raise ValueError("Eingefrorene Baseline-Testfälle wurden verändert")
    return result


def prepare_baseline(
    repository: str | Path,
    instance_id: str,
    base_commit: str,
    config: Mapping[str, str],
    *,
    timeout: int = 300,
) -> tuple[Path, dict[str, Any]]:
    """Erfasst bzw. verwendet bereits dokumentierte Baseline vor dem Agentenlauf."""
    from core.docker_test_runner import run_docker_tests

    repository = Path(repository)
    identity = _identity(instance_id, base_commit, config, config["image_id"])
    fingerprint = _fingerprint(identity)
    path = BASELINE_DIR / instance_id / f"{fingerprint}.json"
    if path.exists():
        record = read_baseline(path, instance_id)
        print(f"[BASELINE] Verwende dokumentierte Baseline: {len(record['cases'])} Tests")
        return path, record

    # Vor der Baseline darf der Agent noch keinen Quellcode verändert haben.
    diff = __import__("subprocess").run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository, capture_output=True, text=True, check=False, timeout=20,
    )
    if diff.returncode or diff.stdout.strip():
        raise RuntimeError("Baseline darf nur auf einem unveränderten, sauberen Basis-Worktree entstehen")

    print(f"[BASELINE] Erfasse originale Repository-Tests für {instance_id} (ohne LLM)", flush=True)
    result = run_docker_tests(repository, instance_id, timeout=timeout)
    if result.status not in ("passed", "failed") or not result.test_cases:
        raise RuntimeError("Unvollständige Baseline – keine sichere Vergleichsgrundlage: " + result.output[-1800:])

    record = {
        "fingerprint": fingerprint,
        "identity": identity,
        "status": result.status,
        "exit_code": result.exit_code,
        "cases": result.test_cases,
        "cases_sha256": hashlib.sha256(json.dumps(result.test_cases, sort_keys=True).encode("utf-8")).hexdigest(),
        "failed_count": sum(c["status"] == "failed" for c in result.test_cases.values()),
        "skipped_count": sum(c["status"] == "skipped" for c in result.test_cases.values()),
        "count": len(result.test_cases),
        "source": "original_repository_tests_only",
        "official_swebench_tests_used": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fail-closed: Existierende Baselines niemals überschreiben.
    try:
        with path.open("x", encoding="utf-8") as target:
            json.dump(record, target, ensure_ascii=False, indent=2)
            target.write("\n")
    except FileExistsError:
        record = read_baseline(path, instance_id)
    print(f"[BASELINE] {record['count']} Tests, {record['failed_count']} vorhandene Fehler; Bericht: {path}")
    return path, record
