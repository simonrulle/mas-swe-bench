"""Ausführungsintegrität des internen Testdienstes, unabhängig von LLM-Urteilen.

Eine gültige (ggf. fachlich erfolglose) Testausführung unterscheidet sich
von einer technischen Nichtausführbarkeit. Keine Nachoptimierung eines Patches.
"""
from __future__ import annotations

import re

EXECUTED = frozenset({
    "inconclusive", "improvement_observed", "reproduction_unresolved",
    "regression_detected",
})

# A failed direct import of a symbol named by the LLM's generated test is a
# test-plan compatibility problem, NOT a broken Docker/Python test transport.
_MISSING_SYMBOL = re.compile(
    r"(?m)^ImportError: cannot import name ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]"
)
_IMPORT_LINE = re.compile(r"^\s*(?:from\s+\S+\s+import|import)\s+")


def _invalid_generated_imports(evidence: dict, cases: list) -> bool:
    """True only if EVERY unassessable test directly imports a missing name.

    A genuine container problem (timeout, missing packages, absent result
    marker, extension build failure, etc.) remains infrastructure_unavailable.
    Inspect both baseline and candidate errors to avoid guessing from one side.
    """
    generated = {
        item.get("name"): item.get("code", "")
        for item in evidence.get("generated_tests", [])
        if isinstance(item, dict) and isinstance(item.get("code"), str)
    }
    if not cases:
        return False
    for case in cases:
        if not isinstance(case, dict):
            return False
        if (case.get("comparison") != "inconclusive_environment"
                or case.get("baseline") != "environment_error"
                or case.get("candidate") != "environment_error"):
            return False
        code = generated.get(case.get("name"), "")
        import_lines = [line for line in code.splitlines()
                        if _IMPORT_LINE.match(line)]
        if not import_lines:
            return False
        for side in ("baseline_error", "candidate_error"):
            error = case.get(side, "")
            if not isinstance(error, str):
                return False
            match = _MISSING_SYMBOL.search(error)
            if match is None or not any(match.group(1) in line
                                        for line in import_lines):
                return False
    return True


def classify_review_execution(state: dict) -> str:
    if state.get("review_status") not in ("accepted", "needs_revision"):
        return "not_run"
    status = state.get("test_status", "not_run")
    if status == "unavailable":
        return "infrastructure_unavailable"
    if status == "invalid_plan":
        return "test_plan_invalid"
    if status == "inconclusive":
        evidence = state.get("review_test_evidence") or {}
        cases = evidence.get("cases") or []
        if cases and all(isinstance(item, dict) and
                         item.get("comparison") == "inconclusive_environment"
                         for item in cases):
            # Der Container-Testdriver hat zwar Ergebnisse geliefert, aber
            # kein Test konnte ein fachliches Ergebnis liefern.
            # Falsche, vom Testdesigner importierte Bezeichner sind keine
            # Docker-/Python-Infrastrukturstörung.
            if _invalid_generated_imports(evidence, cases):
                return "test_plan_invalid"
            return "infrastructure_unavailable"
    if status in EXECUTED:
        return "tests_executed"
    return "not_run"


def infrastructure_problem(state: dict, *, strict: bool) -> str | None:
    """Nur technische Fehler blockieren bei strikter Policy den Hauptlauf.

    Eine nicht erzeugte oder fachlich unzureichende Testsuite bleibt dagegen
    als eigenes Qualitätsmerkmal erfasst und wird nicht in Infrastrukturfehler
    oder automatisch neue Coding-Schleifen umgewandelt.
    """
    if not strict or classify_review_execution(state) != "infrastructure_unavailable":
        return None
    evidence = state.get("review_test_evidence") or {}
    return (
        "Interne Verhaltenstests technisch nicht auswertbar: "
        + str(evidence.get("reason", "keine auswertbare Testantwort"))[:900]
    )
