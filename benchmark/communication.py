"""Kompaktes, rein passives Protokoll von LangGraph-Knotenausgaben.

Keine zusätzlichen Agenten- oder Modellaufrufe. Keine offiziellen SWE-bench-Tests.
Die Protokolle enthalten nur verkürzte Agentenantworten, Werkzeugnamen,
Review-Feedback und Routing-Entscheidungen (keine internen Modellgedanken).
"""
from __future__ import annotations

from typing import Any


def _short(value: Any, limit: int = 2500) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + f" … [gekürzt, {len(text)} Zeichen insgesamt]"


def _visible_message_content(content: Any) -> str:
    """Keine verschlüsselten Reasoning-Blöcke in Kommunikationslogs übernehmen."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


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
                    visible = _visible_message_content(getattr(message, "content", None))
                    if visible:
                        final_answers.append(visible)
        if final_answers:
            event["agent_message"] = _short(final_answers[-1])
        if tools:
            event["tools_called"] = tools
        if node == "coder":
            event["coder_attempt"] = update.get("iteration_count")
    elif node == "reviewer":
        event["review_status"] = update.get("review_status", "not_run")
        event["review_feedback"] = _short(update.get("review_feedback"))
        event["patch_applicable"] = update.get("patch_applicable")
        event["reviewed_iteration"] = update.get("reviewed_iteration")
        evidence = update.get("review_test_evidence") or {}
        event["test_status"] = update.get("test_status", "not_run")
        event["self_generated_test_cases"] = len(evidence.get("cases", []))
        event["review_test_policy_version"] = evidence.get("policy_version", "")
        event["test_evidence_level"] = evidence.get("evidence_level", "not_verified")
        event["test_plan_cache_status"] = (evidence.get("test_plan_cache") or {}).get("status", "not_used")
    elif node == "supervisor":
        event["next_agent"] = update.get("next_agent", "FINISH")
        event["reason"] = _short(update.get("supervisor_reason"))
        event["proposed_agent"] = update.get("supervisor_proposed_agent", "")
        event["decision_source"] = update.get("supervisor_decision_source", "unknown")
    else:
        event["update_fields"] = sorted(str(key) for key in update.keys())
    # Audit der tatsaechlich in den Prompt eingefuegten Analystenberichte.
    receipt = update.get("analysis_receipt")
    if not isinstance(receipt, dict) and node == "reviewer":
        receipt = (update.get("review_checks") or {}).get("analysis_receipt")
    if isinstance(receipt, dict):
        event["analysis_handoff"] = {
            key: receipt.get(key)
            for key in (
                "status", "latest_report_id", "report_ids_in_prompt",
                "last_analyst_attempt_status", "text_chars", "text_sha256",
                "truncated_or_older_omitted", "supervisor_assignment_included"
            ) if key in receipt
        }
    if node == "analyst" and isinstance(update.get("analysis_history"), list):
        latest = update["analysis_history"][-1] if update["analysis_history"] else {}
        event["produced_analysis"] = {
            "report_id": latest.get("report_id"),
            "status": latest.get("status"),
            "summary_chars": len(str(latest.get("summary") or "")),
        }
    return event


def agent_run_evaluable(result: dict[str, Any]) -> bool:
    """Offizielle Bewertung nur nach regulärem Ende oder Tokenbudget-Abbruch.

    Technische Fehler, Benutzerabbruch und andere Abbruchgründe bleiben
    ausgeschlossen. Der ursprüngliche Abschlussstatus wird nie umgeschrieben.
    """
    return (
        result.get("run_status") == "completed"
        or (
            result.get("run_status") == "aborted"
            and result.get("termination_reason") == "token_limit_reached"
        )
    )


def can_evaluate_patch(result: dict[str, Any]) -> bool:
    """Nur einen vorhandenen final exportierten Patch an SWE-bench übergeben."""
    patch = result.get("patch")
    return agent_run_evaluable(result) and isinstance(patch, str) and bool(patch.strip())


def official_result_complete(result: dict[str, Any]) -> bool:
    """Wertung ausschließlich anhand einer tatsächlich erfolgten offiziellen Prüfung.

    Ein Tokenbudget-Abbruch bleibt im run_status erhalten, auch wenn der
    anschließend unabhängig geprüfte letzte Patch erfolgreich war.
    """
    evaluation = result.get("evaluation") or {}
    return (
        agent_run_evaluable(result)
        and evaluation.get("status") == "evaluated"
        and isinstance(evaluation.get("swe_bench_resolved"), bool)
    )
