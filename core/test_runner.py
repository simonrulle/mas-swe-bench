"""Interne Tests: Git-Anwendbarkeit, Repository-Tests, eigene Issue-Reproduktion.

Offizielle SWE-bench-Tests und Referenzpatches bleiben unzugänglich.
"""
from __future__ import annotations

from typing import Any

from benchmark.metrics import record_test
from core.docker_test_runner import run_docker_tests
from core.issue_reproduction import read_reproduction, run_confirmed_reproduction
from core.patch_validation import validate_current_patch
from core.state import AgentState
from core.tools import run_local_tests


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

    if instance_id == "local-calculator":
        record_test()
        result = run_local_tests(state["repo_path"], test_path="test_calculator.py", timeout=60)
        return {
            "patch_applicable": True,
            "test_output": validation.message + "\n" + result["output"],
            "test_exit_code": result["exit_code"],
            "tests_passed": result["passed"],
            "test_status": "passed" if result["passed"] else "failed",
            "regression_test_status": "passed" if result["passed"] else "failed",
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

    record_test()
    regression = run_docker_tests(
        repository=state["repo_path"], instance_id=instance_id, timeout=300,
    )
    details = [validation.message, "=== REGULÄRE REPOSITORY-TESTS ===", regression.output]
    update: dict[str, Any] = {
        "patch_applicable": True,
        "test_output": "\n".join(details),
        "test_exit_code": regression.exit_code,
        "tests_passed": regression.passed,
        "test_status": regression.status,
        "regression_test_status": regression.status,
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
                update["tests_passed"] = regression.passed
    except Exception as exc:
        update["test_status"] = "infrastructure_error"
        update["tests_passed"] = False
        details.append(f"=== ISSUE-REPRODUKTION FEHLER ===\n{type(exc).__name__}: {exc}")

    update["test_output"] = "\n".join(details)[-20000:]
    return update
