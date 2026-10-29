"""Deterministische Testausführung im lokalen Demo-Harness.

WARNUNG: Nicht für fremde/unvertrauenswürdige Repositories verwenden.
Für SWE-bench erfolgt die Testausführung später isoliert im Docker-Harness.
"""
from __future__ import annotations

from typing import Any

from core.state import AgentState
from core.tools import run_local_tests

from benchmark.metrics import record_test


def tester_node(state: AgentState) -> dict[str, Any]:
    """Startet Pytest selbst; das Sprachmodell entscheidet nicht über den Testaufruf."""
    if state.get("instance_id") != "local-calculator":
        # Keine Tests aus fremden Repositories auf dem Host ausführen.
        # False ist hier nur ein Graph-interner Platzhalter, kein
        # SWE-bench-Evaluationsresultat. Der Runner speichert null.
        return {
            "test_output": (
                "SWE-bench-Tests nicht ausgeführt: "
                "Docker-Evaluationsharness noch nicht integriert."
            ),
            "test_exit_code": None,
            "tests_passed": False,
        }

    test_path = "test_calculator.py"  # Nur für unsere lokale Calculator-Demo.
    record_test()
    result = run_local_tests(state["repo_path"], test_path=test_path, timeout=60)
    return {
        "test_output": result["output"],
        "test_exit_code": result["exit_code"],
        "tests_passed": result["passed"],
        # is_resolved absichtlich NICHT setzen: das ist SWE-bench vorbehalten.
    }
