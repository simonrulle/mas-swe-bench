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

"""Deterministischer, versionsgebundener Testplan-Cache im LangGraph-State.

Die Tests werden einmal aus der Issue und dem BASELINE-Code entworfen und
anschließend bei jedem neuen Kandidatenpatch unverändert erneut geprüft.
"""
from __future__ import annotations

import hashlib

from core.review_test_runner import TestCase, validate_cases

# Der einmal geplante Testfall ist über alle Patchrevisionen konstant. Damit
# verändert eine Reparatur nicht stillschweigend den Maßstab ihrer Prüfung.
PLAN_CACHE_POLICY_VERSION = "issue-based-test-plan-cached-per-run-v1"


def serialize_plan(plan: dict, issue: str, analysis: str) -> dict:
    """Nur JSON-kompatible Daten in LangGraph-State aufnehmen."""
    items = plan.get("cases", []) if plan.get("status") == "planned" else []
    return {
        "policy_version": PLAN_CACHE_POLICY_VERSION,
        "issue_sha256": hashlib.sha256(issue.encode("utf-8")).hexdigest(),
        "analysis_sha256": hashlib.sha256(analysis.encode("utf-8")).hexdigest(),
        "status": plan.get("status", "invalid_plan"),
        "rationale": str(plan.get("rationale", ""))[:1000],
        "reason": str(plan.get("reason", ""))[:900],
        "invalid_cases": list(plan.get("invalid_cases", []))[:MAX_PLAN_ERRORS],
        "cases": [{"name": item.name, "category": item.category,
                   "requirement": item.requirement, "code": item.code}
                  for item in items],
    }


MAX_PLAN_ERRORS = 10


def deserialize_plan(cache: dict, issue: str) -> dict | None:
    """Ungültige/alte Cacheeinträge nie als vertrauenswürdigen Code verwenden."""
    if (not isinstance(cache, dict)
            or cache.get("policy_version") != PLAN_CACHE_POLICY_VERSION
            or cache.get("issue_sha256") != hashlib.sha256(issue.encode("utf-8")).hexdigest()):
        return None
    if cache.get("status") != "planned":
        if cache.get("status") != "invalid_plan":
            return None
        return {"status": "invalid_plan", "reason": cache.get("reason", ""),
                "cases": [], "cached": True}
    try:
        cases = [TestCase(name=x["name"], category=x["category"],
                          requirement=x["requirement"], code=x["code"])
                 for x in cache["cases"]]
    except (KeyError, TypeError, ValueError):
        return None
    valid, errors = validate_cases(cases)
    if errors or len(valid) != len(cases) or not valid:
        return None
    return {"status": "planned", "cases": valid,
            "rationale": cache.get("rationale", ""),
            "invalid_cases": list(cache.get("invalid_cases", [])),
            "cached": True}
