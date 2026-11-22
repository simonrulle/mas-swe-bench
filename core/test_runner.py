"""Interne Tests: Git-Anwendbarkeit, Repository-Tests, eigene Issue-Reproduktion.

Offizielle SWE-bench-Tests und Referenzpatches bleiben unzugänglich.
"""
from __future__ import annotations

from typing import Any

from benchmark.metrics import record_test
from core.docker_test_runner import run_docker_tests
from core.baseline_tests import read_baseline
from core.issue_reproduction import read_reproduction, run_confirmed_reproduction
from core.patch_validation import validate_current_patch
from core.state import AgentState


def tester_node(state: AgentState) -> dict[str, Any]:
    instance_id = state.get("instance_id")
    validation = validate_current_patch(state["repo_path"])
    if not validation.applicable:
        return {
            "patch_applicable": False,
            "test_output": validation.message,
            "test_exit_code": None,
            "tests_passed": False,
            "test_status": (
                "infrastructure_error"
                if validation.message.startswith(("Patchvalidierung nicht ausführbar", "Basis-Commit nicht lesbar", "Git-Diff fehlgeschlagen"))
                else "invalid_patch"
            ),
            "regression_test_status": "not_run",
            "issue_reproduction_status": "not_available",
            "issue_reproduction_output": "",
        }

    if not instance_id:
        return {
            "patch_applicable": True,
            "test_output": "Keine Benchmark-Instanz angegeben.",
            "test_exit_code": None,
            "tests_passed": False,
            "test_status": "infrastructure_error",
            "regression_test_status": "not_run",
            "issue_reproduction_status": "not_available",
            "issue_reproduction_output": "",
        }

    details = [validation.message]
    if state.get("internal_repository_tests_available", True) is False:
        # Absence or an unusable baseline is not a successful regression test.
        # It must not abort all 90 tasks, nor be reported as "passed".
        details.append(
            "=== REGULÄRE REPOSITORY-TESTS ===\n"
            "Nicht zuverlässig verfügbar. Keine Aussage über Regressionen möglich. "
            "Die eigene Issue-Reproduktion und Codeprüfung bleiben nutzbar."
        )
        update: dict[str, Any] = {
            "patch_applicable": True,
            "test_output": "\n".join(details),
            "test_exit_code": None,
            "tests_passed": False,
            "test_status": "limited",
            "regression_test_status": "unavailable",
            "regression_raw_status": "not_run",
            "regression_comparison": None,
            "issue_reproduction_status": "not_available",
            "issue_reproduction_output": "",
        }
    else:
        record_test()
        baseline_path = state.get("regression_baseline_file")
        try:
            if baseline_path:
                # In the runner, the baseline is frozen before LLM execution.
                baseline = read_baseline(baseline_path, instance_id)
                regression = run_docker_tests(
                    repository=state["repo_path"], instance_id=instance_id,
                    timeout=300, baseline_record=baseline,
                )
            else:
                # Preserve compatibility with the offline graph validations.
                regression = run_docker_tests(
                    repository=state["repo_path"], instance_id=instance_id, timeout=300,
                )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            return {
                "patch_applicable": True,
                "test_output": f"Baseline-/Docker-Auswertung fehlgeschlagen: {type(exc).__name__}: {exc}",
                "test_exit_code": None,
                "tests_passed": False,
                "test_status": "infrastructure_error",
                "regression_test_status": "infrastructure_error",
                "issue_reproduction_status": "not_available",
            }
        details.extend(["=== REGULÄRE REPOSITORY-TESTS ===", regression.output])
        update = {
            "patch_applicable": True,
            "test_output": "\n".join(details),
            "test_exit_code": regression.exit_code,
            "tests_passed": regression.passed,
            "test_status": regression.status,
            "regression_test_status": regression.status,
            "regression_raw_status": getattr(regression, "raw_status", None),
            "regression_comparison": getattr(regression, "comparison", None),
            "issue_reproduction_status": "not_available",
            "issue_reproduction_output": "",
        }
        if regression.status in {"invalid_patch", "infrastructure_error"}:
            return update

    try:
        record = read_reproduction(state["repo_path"])
        if record is None:
            details.append("=== EIGENE ISSUE-REPRODUKTION ===\nNicht vorhanden; Issue-Erfuellung bleibt unsicher.")
        else:
            # Die Reproduktion ist vor dem Coding eingefroren und wird hier
            # unveraendert gegen den aktuellen Patch ausgefuehrt.
            outcome = run_confirmed_reproduction(state["repo_path"], instance_id)
            update["issue_reproduction_status"] = outcome.status
            update["issue_reproduction_output"] = outcome.output
            update["issue_reproduction_baseline"] = record["baseline_status"]
            update["issue_reproduction_code"] = record["code"]
            update["issue_reproduction_baseline_output"] = record.get("baseline_output", "")
            details.append(
                "=== EIGENE ISSUE-REPRODUKTION ===\n"
                f"Baseline: {record['baseline_status']} | Nach Patch: {outcome.status}\n"
                + outcome.output
            )
            print(f"[ISSUE-REPRODUKTION] Baseline: {record['baseline_status']}; Patch: {outcome.status}")
            if outcome.status == "infrastructure_error":
                update["test_status"] = "infrastructure_error"
                update["tests_passed"] = False
            elif outcome.status == "failed":
                update["test_status"] = "failed"
                update["tests_passed"] = False
            elif outcome.status == "passed":
                # A passed reproduction is not proof of unrun regression tests.
                update["tests_passed"] = (
                    update["regression_test_status"] == "passed"
                    and update["test_status"] == "passed"
                )
    except Exception as exc:
        update["test_status"] = "infrastructure_error"
        update["tests_passed"] = False
        details.append(f"=== ISSUE-REPRODUKTION FEHLER ===\n{type(exc).__name__}: {exc}")

    update["test_output"] = "\n".join(details)[-20000:]
    return update
