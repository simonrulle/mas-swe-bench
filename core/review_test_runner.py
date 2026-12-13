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

"""Isolierter Vergleich SELBST ERZEUGTER Verhaltenstests vor/nach dem Patch.

Keine SWE-bench test_patch-, gold_patch- oder FAIL_TO_PASS-Daten; keine lokalen
Host-Tests, keine Testdateien aus dem Repository. Fehlende historische
Abhängigkeiten/Images führen zu 'unavailable', niemals zu einem Fehlurteil.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from core.docker_patch_workspace import PATCH_TARGET, prepare_patch_workspace

POLICY_VERSION = "generated-behavior-tests-baseline-patch-isolated-docker-v3-ascii-json"
MAX_TEST_CASES = 3
MAX_CASE_CHARS = 6_000
MAX_TOTAL_CODE_CHARS = 15_000
MAX_OUTPUT_CHARS = 3_500
CONTAINER_TIMEOUT_SECONDS = 90
IMAGE_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]+__[a-zA-Z0-9_.-]+-[0-9]+$")
RESULT_PREFIX = "MAS_TEST_RESULT_V1:"
CASE_TIMEOUT_SECONDS = 25


@dataclass(frozen=True)
class TestCase:
    name: str
    requirement: str
    category: Literal["reproduction", "invariant"]
    code: str


def image_name(instance_id: str) -> str:
    """Nur öffentliches Instance-ID-Schema, niemals Benchmark-Testfelder."""
    if not IMAGE_PATTERN.fullmatch(instance_id):
        raise ValueError(f"Ungültige Instanz-ID: {instance_id!r}")
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_').lower()}:latest"


def check_image(instance_id: str) -> tuple[str | None, str]:
    """Keine impliziten Pulls oder Image-Builds im gemessenen Agentenlauf."""
    try:
        name = image_name(instance_id)
        cp = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", name],
                            capture_output=True, text=True, timeout=15, check=False)
        if cp.returncode == 0 and cp.stdout.strip().startswith("sha256:"):
            return name, cp.stdout.strip()
        return None, f"Docker-Image fehlt oder ist nicht verfügbar: {name}. Vorab mit docker pull laden."
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return None, f"Docker-Vorprüfung fehlgeschlagen: {type(exc).__name__}: {exc}"


def check_review_environment(repository: str | Path, image: str) -> tuple[bool, str]:
    """Unkostenfreie Docker-Vorprüfung vor dem LLM-Testdesign.

    Prüft Git-Verwandtschaft und den Python-Interpreter. Eine vorhandene
    Container-Tagbezeichnung allein genügt für historische Repositories nicht.
    Keine Codeänderung, keine Tests, kein Zugriff auf Benchmark-Testpatches.
    """
    root = Path(repository).resolve()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, check=False, timeout=12)
        sha = head.stdout.strip()
        if head.returncode != 0 or not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
            return False, "Basis-Commit des Repositorys nicht lesbar"
        # sha ist bereits auf einen 40-stelligen Hexwert eingeschränkt.
        script = (
            "set -eu; cd /testbed; "
            f"git cat-file -e '{sha}^{{commit}}' >/dev/null; "
            f"git merge-base --is-ancestor '{sha}' HEAD; "
            "python -c 'import sys; assert sys.version_info.major == 3'"
        )
        container_name = f"mas-review-env-{uuid.uuid4().hex[:12]}"
        try:
            cp = subprocess.run(
                ["docker", "run", "--rm", "--name", container_name,
                 "--network", "none", "--cap-drop", "ALL",
                 "--security-opt", "no-new-privileges", "--memory", "4g",
                 "--cpus", "2", "--pids-limit", "256", "--workdir", "/testbed",
                 "--entrypoint", "/bin/bash", image, "-lc", script],
                capture_output=True, text=True, check=False, timeout=35,
            )
        except subprocess.TimeoutExpired:
            try:
                subprocess.run(["docker", "rm", "-f", container_name],
                               capture_output=True, check=False, timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                pass
            return False, "Docker-Umgebungsprüfung: Timeout"
        if cp.returncode != 0:
            return False, (
                "Docker-Image/Commit/Python nicht kompatibel: "
                + (cp.stderr or cp.stdout).strip()[-500:]
            )
        return True, "historischer Basis-Commit und Python im Image vorhanden"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Docker-Umgebungsprüfung: {type(exc).__name__}: {exc}"


def validate_cases(cases: list[TestCase]) -> tuple[list[TestCase], list[str]]:
    """Nur syntaktisch valide, begrenzte Skripte. Code wird NICHT auf dem Host ausgeführt."""
    valid: list[TestCase] = []
    invalid: list[str] = []
    size = 0
    for case in cases[:MAX_TEST_CASES]:
        if not isinstance(case.code, str) or not case.code.strip() or len(case.code) > MAX_CASE_CHARS:
            invalid.append(f"{case.name[:60]}: leer/zu lang")
            continue
        if not isinstance(case.name, str) or not isinstance(case.requirement, str):
            invalid.append("Ungültige Testbezeichnung oder Anforderung")
            continue
        if case.category not in ("reproduction", "invariant"):
            invalid.append(f"{case.name[:60]}: unbekannte Kategorie")
            continue
        if size + len(case.code) > MAX_TOTAL_CODE_CHARS:
            invalid.append(f"{case.name[:60]}: Gesamtlimit")
            continue
        try:
            tree = ast.parse(case.code, mode="exec")
        except (SyntaxError, ValueError, RecursionError) as exc:
            invalid.append(f"{case.name[:60]}: Syntaxfehler: {exc}")
            continue
        forbidden = []
        if not any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
            forbidden.append("keine prüfbare assert-Anweisung")
        # Keine Python-API-Blacklist: reguläre Dateizugriffe, tempfile, os,
        # subprocess und die projektspezifischen APIs sind für Reproduktionen
        # notwendig. Der Code läuft ausschließlich in zwei isolierten Containern.
        # Verboten bleiben direkte Bezüge zu Benchmark-Referenzdaten und zu
        # Repository-Testmodulen. Dies ist ein Provenienzfilter, KEIN Sandbox-
        # Beweis; die eigentliche Ausführungsgrenze muss Docker erzwingen.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = ([alias.name for alias in node.names]
                         if isinstance(node, ast.Import)
                         else [node.module or ""])
                for fullname in names:
                    parts = fullname.lower().split(".")
                    if (parts[0] == "swebench"
                            or any(part == "tests" or part.startswith("test_")
                                   for part in parts)):
                        forbidden.append("Benchmark-/Repository-Testimport")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literal = node.value.lower().replace("\\", "/")
                if any(term in literal for term in (
                        "test_patch", "gold_patch", "fail_to_pass", "pass_to_pass",
                        ".git/", "tests/", "pytest_cache")):
                    forbidden.append("Benchmark-Testdaten/Repository-Testpfad")
        if forbidden:
            invalid.append(f"{case.name[:60]}: " + "; ".join(sorted(set(forbidden)))[:300])
            continue
        valid.append(case)
        size += len(case.code)
    return valid, invalid


def _test_driver(cases: list[TestCase]) -> str:
    """Testfall-Trennung: eigener Unterprozess und Scratch-Dir je Testfall.

    Der Driver selbst läuft ausschließlich in einem Docker-Container.
    Testskripte können Python/CLI/Dateisystem frei benutzen, ohne den
    Python-Interpreter des nächsten Falls zu beeinflussen.
    """
    data = [{"name": case.name[:100], "category": case.category,
             "code": case.code} for case in cases]
    payload = repr(json.dumps(data, ensure_ascii=False))
    return f'''import json, os, subprocess, sys, tempfile
cases = json.loads({payload})
results = []
for case in cases:
    with tempfile.TemporaryDirectory(prefix="mas-review-case-", dir="/tmp") as scratch:
        path = os.path.join(scratch, "check.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(case["code"])
        env = os.environ.copy()
        env["MAS_REVIEW_SCRATCH"] = scratch
        # Die historischen Images verwenden teils editable Installs, teils
        # direkte Source-Layouts; der Subprozess muss beide finden können.
        env["PYTHONPATH"] = os.pathsep.join(
            ["/testbed", "/testbed/src", env.get("PYTHONPATH", "")]
        )
        try:
            # Python 3.6: capture_output/text gibt es erst ab 3.7.
            result = subprocess.run([sys.executable, path], cwd=os.getcwd(),
                                    env=env,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    universal_newlines=True,
                                    errors="replace", timeout={CASE_TIMEOUT_SECONDS},
                                    check=False)
        except subprocess.TimeoutExpired:
            outcome = "environment_error"
            detail = "Timeout je Prüffall nach {CASE_TIMEOUT_SECONDS} Sekunden"
        except OSError as exc:
            outcome = "environment_error"
            detail = str(exc)[-700:]
        else:
            detail = (result.stderr or result.stdout)[-1000:]
            if result.returncode == 0:
                outcome = "passed"
            elif ("ModuleNotFoundError" in detail or "ImportError" in detail
                  or "Rebuilding extension modules" in detail):
                outcome = "environment_error"
            else:
                outcome = "failed"
        results.append({{"name":case["name"],"status":outcome,"detail":detail}})
# Historische Container koennen ASCII als stdout-Encoding verwenden.
# JSON-Escapes sind verlustfrei und unabhaengig von LC_ALL/PYTHONIOENCODING.
print("{RESULT_PREFIX}" + json.dumps(results, ensure_ascii=True), flush=True)
'''


def _read_results(output: str, count: int) -> list[dict] | None:
    """Extrahiert strukturierte Testfallresultate aus der Docker-Standardausgabe.

    Akzeptiert nur vollständige Resultatlisten mit erwarteter Fallzahl und
    wohlgeformten Statusfeldern."""
    for line in reversed(output.splitlines()):
        if not line.startswith(RESULT_PREFIX):
            continue
        try:
            parsed = json.loads(line[len(RESULT_PREFIX):])
            if (isinstance(parsed, list) and len(parsed) == count
                    and all(isinstance(x, dict) and x.get("status") in
                            {"passed", "failed", "environment_error"} for x in parsed)):
                return parsed
        except (ValueError, TypeError):
            pass
    return None


def _run_once(image: str, script_path: Path,
              patch_path: Path, setup_script: str) -> dict:
    """Führt einen Testtreiber in genau einem isolierten Docker-Container aus.

    Übergibt Skripte und Codezustand, begrenzt Ressourcen und schaltet das
    Netzwerk ab. Liefert den technischen Status und die erfassten Ausgaben."""
    name = f"mas-review-{uuid.uuid4().hex[:12]}"
    command = ["docker", "run", "--rm", "--name", name,
               "--network", "none", "--memory", "4g", "--cpus", "2",
               "--pids-limit", "256", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges",
               "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m,mode=1777",
               "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONNOUSERSITE=1",
               "--mount", f"type=bind,src={script_path},dst=/mas-generated-review-test.py,readonly",
               "--mount", f"type=bind,src={patch_path},dst={PATCH_TARGET},readonly",
               "--workdir", "/testbed", "--entrypoint", "/bin/bash", image,
               "-lc", setup_script + "set -o pipefail\npython /mas-generated-review-test.py 2>&1 | tail -c 18000\n"]
    try:
        from benchmark.metrics import record_test
        record_test()
        cp = subprocess.run(command, capture_output=True, text=True,
                            timeout=CONTAINER_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        # --rm entfernt nur regulär beendete Container, nicht Timeout-Kills.
        try:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                           timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return {"status": "unavailable", "reason": "timeout", "exit_code": None}
    except OSError as exc:
        return {"status": "unavailable", "reason": f"docker_error: {exc}", "exit_code": None}
    output = (cp.stdout + "\n" + cp.stderr)[-MAX_OUTPUT_CHARS:]
    if cp.returncode in (70, 78, 125, 126, 127, 137) or "INFRA_TESTBED_" in output:
        return {"status": "unavailable", "reason": output[-1200:], "exit_code": cp.returncode}
    return {"status": "executed", "raw_output": cp.stdout[-18000:],
            "exit_code": cp.returncode, "stderr": cp.stderr[-900:]}


def compare_results(cases: list[TestCase], baseline: list[dict], candidate: list[dict]) -> dict:
    """Vorher/Nachher ohne Erfolgsgarantie; keine Test-Evidence = nicht geprüft."""
    comparisons = []
    for test, base, patched in zip(cases, baseline, candidate):
        before, after = base["status"], patched["status"]
        if "environment_error" in (before, after):
            outcome = "inconclusive_environment"
        elif before == "passed" and after == "failed":
            outcome = "regression"
        elif test.category == "reproduction":
            outcome = ("improved" if before == "failed" and after == "passed" else
                       "unresolved" if before == "failed" and after == "failed" else
                       "baseline_already_passed" if before == "passed" else "inconclusive")
        else:
            outcome = ("regression" if before == "passed" and after == "failed" else
                       "preserved" if before == "passed" and after == "passed" else
                       "invalid_baseline" if before == "failed" else "inconclusive")
        comparisons.append({"name": test.name, "category": test.category,
                            "requirement": test.requirement,
                            "baseline": before, "candidate": after,
                            "baseline_error": base.get("detail", "")[:450],
                            "candidate_error": patched.get("detail", "")[:450],
                            "comparison": outcome})
    labels = [item["comparison"] for item in comparisons]
    return {"status": ("regression_detected" if "regression" in labels else
                       "reproduction_unresolved" if "unresolved" in labels else
                       "improvement_observed" if "improved" in labels else "inconclusive"),
            "cases": comparisons,
            "reproductions_improved": labels.count("improved"),
            "regressions": labels.count("regression"),
            "unresolved": labels.count("unresolved")}


# Interne, selbst entworfene Verhaltenstests sind ausschließlich Feedback für
# die Agenten; sie ersetzen niemals die offizielle SWE-bench-Evaluation.
def run_generated_tests(repository: str | Path, instance_id: str,
                        cases: list[TestCase], *, prepared_image: str | None = None,
                        image_id: str = "") -> dict:
    """Führt dieselbe Testsuite separat auf Basis und Kandidat aus.

    Kann Docker nicht verwendet werden, ist das Ergebnis ausnahmslos 'unavailable'.
    Diese Funktion verwendet keine SWE-bench-Bewertungsdaten.
    """
    selected, errors = validate_cases(cases)
    report = {"policy_version": POLICY_VERSION, "status": "unavailable",
              "evidence_level": "not_verified", "invalid_cases": errors,
              "cases": [], "image_id": image_id}
    if not selected:
        report["reason"] = "Keine syntaktisch gültigen Prüffälle"
        return report
    image = prepared_image
    if not image:
        image, image_id = check_image(instance_id)
    report["image_id"] = image_id
    if not image:
        report["reason"] = image_id
        return report
    root = Path(repository).resolve()
    report["generated_tests"] = [
        {"name": c.name, "category": c.category, "requirement": c.requirement,
         "sha256": hashlib.sha256(c.code.encode()).hexdigest(), "code": c.code}
        for c in selected
    ]
    with tempfile.TemporaryDirectory(prefix="mas-review-tests-") as folder:
        destination = Path(folder)
        script = destination / "review-tests.py"
        script.write_text(_test_driver(selected), encoding="utf-8")
        try:
            patch, setup_base = prepare_patch_workspace(root, destination, apply_patch=False)
            _, setup_patch = prepare_patch_workspace(root, destination, apply_patch=True)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            report["reason"] = f"Git-Patch-Vorbereitung fehlgeschlagen: {exc}"
            return report
        baseline = _run_once(image, script, patch, setup_base)
        if baseline["status"] != "executed":
            report["reason"] = "Baseline: " + baseline.get("reason", "unavailable")
            return report
        candidate = _run_once(image, script, patch, setup_patch)
        if candidate["status"] != "executed":
            report["reason"] = "Patch: " + candidate.get("reason", "unavailable")
            return report
    base_cases = _read_results(baseline["raw_output"], len(selected))
    patch_cases = _read_results(candidate["raw_output"], len(selected))
    if base_cases is None or patch_cases is None:
        # Der bisherige generische Fehler verbarg, WARUM der Testdriver nicht
        # bis zur abschließenden MAS_TEST_RESULT_V1-Markierung gekommen ist.
        # Nur begrenzte Auszüge speichern; keine Dumps ganzer Testausgaben.
        report["reason"] = (
            "Unvollständige Testresultate; "
            f"Baseline: {'Ergebnis fehlt/ungültig' if base_cases is None else 'OK'} "
            f"(Exit {baseline.get('exit_code')}); "
            f"Patch: {'Ergebnis fehlt/ungültig' if patch_cases is None else 'OK'} "
            f"(Exit {candidate.get('exit_code')}). "
            "Details unter execution_diagnostics."
        )
        report["baseline_exit_code"] = baseline.get("exit_code")
        report["candidate_exit_code"] = candidate.get("exit_code")
        report["execution_diagnostics"] = {
            label: {
                "exit_code": run.get("exit_code"),
                "result_marker_present": RESULT_PREFIX in run.get("raw_output", ""),
                "valid_result_list": parsed is not None,
                "stdout_tail": run.get("raw_output", "")[-1800:],
                "stderr_tail": run.get("stderr", "")[-1200:],
            }
            for label, run, parsed in (
                ("baseline", baseline, base_cases),
                ("candidate", candidate, patch_cases),
            )
        }
        return report
    report.update(compare_results(selected, base_cases, patch_cases))
    report["evidence_level"] = {
        "improvement_observed": "reproduction_improved",
        "regression_detected": "regression_observed",
        "reproduction_unresolved": "reproduction_still_fails",
        "inconclusive": "no_repair_demonstrated",
    }[report["status"]]
    if report["status"] == "inconclusive":
        comparable = [x["comparison"] for x in report["cases"]
                      if x["comparison"] != "inconclusive_environment"]
        if not comparable:
            report["evidence_level"] = "not_verified"
        elif all(x == "preserved" for x in comparable):
            report["evidence_level"] = "invariants_only"
    return report
