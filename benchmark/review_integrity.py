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

"""Ausführungsintegrität des internen Testdienstes, unabhängig von LLM-Urteilen.

Eine gültige (ggf. fachlich erfolglose) Testausführung unterscheidet sich
von einer technischen Nichtausführbarkeit. Keine Nachoptimierung eines Patches.
"""
from __future__ import annotations

import ast
import re

CLASSIFICATION_POLICY_VERSION = "generated-direct-test-dependency-v23"
# Narrowly audited optional imports; do not treat missing repository modules as harmless.
OPTIONAL_GENERATED_TEST_MODULES = frozenset({"numpy", "Cython"})
_MISSING_MODULE = re.compile(r"(?m)^ModuleNotFoundError: No module named [\'\"]([A-Za-z_][A-Za-z0-9_.]*)[\'\"]\s*$")
_DIRECT_TEST_LINE = re.compile(r"File [\'\"][^\'\"]*/check\.py[\'\"], line (\d+), in <module>")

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


def generated_test_missing_dependencies(evidence: dict, cases: list) -> tuple[str, ...]:
    """Return explicitly imported missing optional modules, only when *all*
    unassessable generated cases show the same direct-import failure on both
    baseline and candidate. No generic ImportError, transitive failure, timeout,
    project import, or missing result marker is exempted from strict checking.
    """
    generated = {
        entry.get("name"): entry.get("code")
        for entry in evidence.get("generated_tests", [])
        if isinstance(entry, dict) and isinstance(entry.get("code"), str)
    }
    if not cases:
        return ()
    found = set()
    for case in cases:
        if (not isinstance(case, dict)
                or case.get("comparison") != "inconclusive_environment"
                or case.get("baseline") != "environment_error"
                or case.get("candidate") != "environment_error"):
            return ()
        code = generated.get(case.get("name"))
        if not isinstance(code, str):
            return ()
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return ()
        direct_imports = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                direct_imports[node.lineno] = {name.name.split(".")[0] for name in node.names}
            elif isinstance(node, ast.ImportFrom):
                direct_imports[node.lineno] = {(node.module or "").split(".")[0]}
        for side in ("baseline_error", "candidate_error"):
            error = case.get(side)
            if not isinstance(error, str):
                return ()
            match = _MISSING_MODULE.search(error)
            if not match:
                return ()
            missing = match.group(1).split(".")[0]
            if missing not in OPTIONAL_GENERATED_TEST_MODULES:
                return ()
            # The traceback must point to the generated check.py file at the
            # exact import statement, not an indirect dependency of the project.
            frames = list(_DIRECT_TEST_LINE.finditer(error))
            if not frames:
                return ()
            line = int(frames[-1].group(1))
            if missing not in direct_imports.get(line, set()):
                return ()
            if line < 1 or line > len(code.splitlines()):
                return ()
            if code.splitlines()[line - 1].strip() not in error:
                return ()
            found.add(missing)
    return tuple(sorted(found))


def classify_review_execution(state: dict) -> str:
    """Klassifiziert die technische Durchführbarkeit des internen Reviews.

    Unterscheidet fachliche Prüfbefunde von Abhängigkeits- oder
    Infrastrukturproblemen; das offizielle SWE-bench-Ergebnis wird hier nicht bestimmt."""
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
            if generated_test_missing_dependencies(evidence, cases):
                return "test_dependency_unavailable"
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
