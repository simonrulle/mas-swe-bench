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

"""Einheitliche passive Terminalansicht für sequenziell, zyklisch, hierarchisch.

Alle Daten stammen aus bereits beendeten LangGraph-Knoten und dem State.
Keine Modelle, kein Docker, keine Test- oder Routingentscheidungen hier.
JSON-Audit und Graphstruktur bleiben unverändert.
"""
from __future__ import annotations

from typing import Any

from core.limits import MAX_CODER_ATTEMPTS, cyclic_next


# Nur Anzeige: interne Knotenidentifikatoren bleiben fuer Graph, Audit und
# bestehende Auswertungen stabil (insbesondere node='reviewer').
VISIBLE_ROLES = {
    "analyst": "ANALYST",
    "coder": "CODER",
    "reviewer": "EVALUATOR/TESTER",
    "supervisor": "SUPERVISOR",
}


def _one_line(value: Any, max_chars: int = 280) -> str:
    """Bereitet untrusted Agentenausgaben für eine sichere einzeilige Terminalanzeige auf.

    Entfernt nicht druckbare Steuerzeichen und begrenzt die Ausgabelänge."""
    text = " ".join(str(value or "").split())
    # Agenten- und Issue-Texte sind untrusted: keine ANSI- oder anderen
    # Terminal-Steuerzeichen unverändert an die lokale Konsole übergeben.
    text = "".join(char for char in text if ord(char) >= 32 and ord(char) != 127)
    return text if len(text) <= max_chars else text[:max_chars] + "…"


def _case_counts(evidence: dict[str, Any]) -> tuple[int, int, int, int]:
    """(Verbesserungen, Erhalt, Regressionen, ohne eindeutigen Beleg)."""
    improved = preserved = regressions = unresolved = 0
    for case in evidence.get("cases") or []:
        if not isinstance(case, dict):
            continue
        baseline, candidate = case.get("baseline"), case.get("candidate")
        if baseline == "failed" and candidate == "passed":
            improved += 1
        elif baseline == "passed" and candidate == "passed":
            preserved += 1
        elif baseline == "passed" and candidate == "failed":
            regressions += 1
        else:
            unresolved += 1
    return improved, preserved, regressions, unresolved


def terminal_lines_for_event(event: dict[str, Any], update: dict[str, Any],
                             architecture: str) -> list[str]:
    """Formatiert genau EIN abgeschlossenes Knoten-Update; keine Entscheidungen."""
    node = event.get("agent")
    if node == "analyst":
        message = _one_line(event.get("agent_message"), 340)
        tools = event.get("tools_called") or []
        lines = ["[ANALYST] Analyse abgeschlossen"]
        if message:
            lines.append(f"[ANALYST] Befund: {message}")
        if tools:
            lines.append(f"[ANALYST] Werkzeugaufrufe: {len(tools)}")
        return lines

    if node == "coder":
        attempt = event.get("coder_attempt")
        lines = [f"[CODER] Versuch {attempt}/{MAX_CODER_ATTEMPTS} abgeschlossen"
                 if isinstance(attempt, int) else "[CODER] Versuch abgeschlossen"]
        if event.get("agent_message"):
            lines.append("[CODER] Ergebnis: " + _one_line(event["agent_message"], 340))
        # Hinweis nur auf tatsächliche Update-Daten; keine Aussage über Patch-Gültigkeit.
        if "current_patch" in update:
            lines.append("[CODER] Patch im State: " + (
                "vorhanden" if str(update.get("current_patch") or "").strip() else "leer"))
        return lines

    if node == "reviewer":
        evidence = update.get("review_test_evidence") or {}
        if not isinstance(evidence, dict):
            evidence = {}
        stored_plan = update.get("review_test_plan") or {}
        plan = stored_plan if isinstance(stored_plan, dict) else {}
        generated = evidence.get("generated_tests") or plan.get("cases") or []
        generated_count = len(generated) if isinstance(generated, list) else 0
        cases = evidence.get("cases") or []
        count = len(cases) if isinstance(cases, list) else 0
        test_status = event.get("test_status", "not_run")
        evidence_level = event.get("test_evidence_level", "not_verified")
        lines = ["[EVALUATOR/TESTER] Interne Prüfung abgeschlossen",
                 f"[TESTER] Testfälle generiert/geplant: {generated_count}; "
                 f"auswertbar: {count}; Status: {test_status}; Evidenz: {evidence_level}"]
        if count:
            improved, preserved, regressions, unresolved = _case_counts(evidence)
            lines.append(f"[TESTER] FAIL→PASS: {improved}; PASS→PASS: {preserved}; "
                         f"PASS→FAIL: {regressions}; sonstige: {unresolved}")
            for case in cases[:3]:
                if isinstance(case, dict):
                    lines.append("[TESTER] " + _one_line(case.get("name"), 95) + ": "
                                 + str(case.get("baseline", "?")) + " -> "
                                 + str(case.get("candidate", "?")))
        elif test_status in ("unavailable", "invalid_plan", "not_run"):
            reason = _one_line(evidence.get("reason"), 220)
            lines.append("[TESTER] Keine verifizierte Testevidenz" +
                         (f"; Grund: {reason}" if reason else ""))
        verdict = event.get("review_status", "not_run")
        lines.append(f"[REVIEW] LLM-Entscheidung: {verdict}")
        feedback = _one_line(event.get("review_feedback"), 420)
        if feedback:
            lines.append(f"[REVIEW] Begründung: {feedback}")
        return lines

    if node == "supervisor":
        choice = event.get("next_agent", "FINISH")
        source = event.get("decision_source", "unknown")
        reason = _one_line(event.get("reason"), 360)
        lines = [f"[SUPERVISOR] Entscheidung ({source}): {choice}"]
        if reason:
            lines.append(f"[SUPERVISOR] Begründung: {reason}")
        return lines

    return []


def terminal_route_after_review(architecture: str, state: dict[str, Any]) -> list[str]:
    """Lesender Spiegel der echten zyklischen Routingregel, keine neue Route."""
    if architecture == "sequential":
        return ["[ROUTING] Sequentiell: Evaluator/Tester -> END (fest)"]
    if architecture != "cyclic":
        return []  # Im hierarchischen Graphen entscheidet das Supervisor-LLM.
    route = cyclic_next(state)
    verdict = state.get("review_status", "not_run")
    if route == "coder":
        attempt = int(state.get("iteration_count", 0)) + 1
        return [f"[ROUTING] Zyklisch: {verdict} -> coder "
                f"(Versuch {attempt}/{MAX_CODER_ATTEMPTS})"]
    if state.get("stagnant_patch_count", 0) > 0:
        reason = "kein Patch-Fortschritt"
    elif (verdict == "needs_revision"
          and state.get("iteration_count", 0) >= MAX_CODER_ATTEMPTS):
        reason = "maximale Coder-Versuche"
    else:
        reason = verdict
    return [f"[ROUTING] Zyklisch: {reason} -> END"]
