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
    test_path = "test_calculator.py"  # Nur für unsere lokale Calculator-Demo.
    record_test()
    result = run_local_tests(state["repo_path"], test_path=test_path, timeout=60)
    return {
        "test_output": result["output"],
        "test_exit_code": result["exit_code"],
        "tests_passed": result["passed"],
        # is_resolved absichtlich NICHT setzen: das ist SWE-bench vorbehalten.
    }
