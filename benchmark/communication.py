"""Kompaktes, rein passives Protokoll von LangGraph-Knotenausgaben.

Keine zusätzlichen Agenten- oder Modellaufrufe. Keine offiziellen SWE-bench-Tests.
Die Protokolle enthalten nur verkürzte Agentenantworten, Werkzeugnamen,
Testfeedback und Routing-Entscheidungen (keine internen Modellgedanken).
"""
from __future__ import annotations

from typing import Any


def _short(value: Any, limit: int = 2500) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + f" … [gekürzt, {len(text)} Zeichen insgesamt]"


def event_from_update(
    node: str,
    update: dict[str, Any],
    *,
    sequence: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Nur bereits vorhandene Knotenausgaben protokollieren."""
    event: dict[str, Any] = {
        "sequence": sequence,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "agent": node,
    }
    messages = update.get("messages") or []
    if node in ("analyst", "coder"):
        final_answers = []
        tools = []
        for message in messages:
            message_type = getattr(message, "type", "")
            if message_type == "ai":
                for call in (getattr(message, "tool_calls", None) or []):
                    if isinstance(call, dict):
                        tools.append(str(call.get("name", "unbekannt")))
                if not getattr(message, "tool_calls", None):
                    if getattr(message, "content", None):
                        final_answers.append(message.content)
        if final_answers:
            event["agent_message"] = _short(final_answers[-1])
        if tools:
            event["tools_called"] = tools
        if node == "coder":
            event["coder_attempt"] = update.get("iteration_count")
    elif node == "tester":
        event["test_status"] = update.get("test_status", "not_run")
        event["regression_test_status"] = update.get("regression_test_status", "not_run")
        event["issue_reproduction_status"] = update.get("issue_reproduction_status", "not_available")
        event["test_feedback"] = _short(update.get("test_output"), 1500)
    elif node == "evaluator":
        event["review_status"] = update.get("review_status", "not_run")
        event["review_feedback"] = _short(update.get("review_feedback"))
    elif node == "supervisor":
        event["next_agent"] = update.get("next_agent", "FINISH")
        event["reason"] = _short(update.get("supervisor_reason"))
    else:
        event["update_fields"] = sorted(str(key) for key in update.keys())
    return event


def official_result_complete(result: dict[str, Any]) -> bool:
    """Nur offizielle boolesche Bewertungen zählen als gültiges Ergebnis."""
    evaluation = result.get("evaluation") or {}
    return (
        result.get("run_status") == "completed"
        and evaluation.get("status") == "evaluated"
        and isinstance(evaluation.get("swe_bench_resolved"), bool)
    )
