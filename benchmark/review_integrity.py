"""Ausführungsintegrität des internen Testdienstes, unabhängig von LLM-Urteilen.

Eine gültige (ggf. fachlich erfolglose) Testausführung unterscheidet sich
von einer technischen Nichtausführbarkeit. Keine Nachoptimierung eines Patches.
"""
from __future__ import annotations

EXECUTED = frozenset({
    "inconclusive", "improvement_observed", "reproduction_unresolved",
    "regression_detected",
})


def classify_review_execution(state: dict) -> str:
    if state.get("review_status") not in ("accepted", "needs_revision"):
        return "not_run"
    status = state.get("test_status", "not_run")
    if status == "unavailable":
        return "infrastructure_unavailable"
    if status == "invalid_plan":
        return "test_plan_invalid"
    if status == "inconclusive":
        cases = (state.get("review_test_evidence") or {}).get("cases") or []
        if cases and all(isinstance(item, dict) and
                         item.get("comparison") == "inconclusive_environment"
                         for item in cases):
            # Container-Testdriver hat Ergebnisse geliefert, aber KEIN Test
            # konnte wegen einer Umgebungsstörung wirklich beurteilt werden.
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
