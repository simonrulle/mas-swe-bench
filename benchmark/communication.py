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

"""Kompaktes, rein passives Protokoll von LangGraph-Knotenausgaben.

Keine zusätzlichen Agenten- oder Modellaufrufe. Keine offiziellen SWE-bench-Tests.
Die Protokolle enthalten nur verkürzte Agentenantworten, Werkzeugnamen,
Review-Feedback und Routing-Entscheidungen (keine internen Modellgedanken).
"""
from __future__ import annotations

from typing import Any


def _short(value: Any, limit: int = 2500) -> str:
    """Wandelt einen Wert in eine für Logs gekürzte Textdarstellung um.

    Erhält kurze Texte unverändert und kennzeichnet abgeschnittene Inhalte
    mit der ursprünglichen Gesamtlänge."""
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


def review_dependency_recovery_valid(result: dict[str, Any]) -> bool:
    """Audited former error may go to the *independent* official harness.

    Preserve its original error status, review evidence, graph, and metrics.
    Only an accepted, exported patch with a verified direct missing generated
    test import can be evaluated. No generic infrastructure error is eligible.
    """
    from benchmark.review_integrity import (
        CLASSIFICATION_POLICY_VERSION, classify_review_execution,
    )
    evaluation = result.get("evaluation") or {}
    evidence = evaluation.get("review_test_evidence") or {}
    recovery = evaluation.get("review_dependency_recovery") or {}
    events = (result.get("communication_log") or {}).get("events") or []
    if not (result.get("run_status") == "error"
            and result.get("termination_reason") == "review_test_infrastructure_error"
            and evaluation.get("review_execution_integrity") == "test_dependency_unavailable"
            and isinstance(recovery, dict)
            and recovery.get("policy_version") == CLASSIFICATION_POLICY_VERSION
            and recovery.get("original_run_status") == "error"
            and recovery.get("original_termination_reason") == "review_test_infrastructure_error"
            and recovery.get("original_execution_integrity") == "infrastructure_unavailable"
            and evaluation.get("review_status") == "accepted"
            and evaluation.get("patch_applicable") is True
            and isinstance(result.get("patch"), str)
            and result["patch"].startswith("diff --git ")
            and isinstance(events, list) and bool(events)):
        return False
    final = events[-1]
    arch = result.get("architecture")
    if arch in ("cyclic", "sequential"):
        if final.get("agent") != "reviewer" or final.get("review_status") != "accepted":
            return False
    elif arch == "supervisor":
        if final.get("agent") != "supervisor" or final.get("next_agent") != "FINISH":
            return False
    else:
        return False
    state = {
        "review_status": evaluation.get("review_status"),
        "test_status": evaluation.get("test_status"),
        "review_test_evidence": evidence,
    }
    return classify_review_execution(state) == "test_dependency_unavailable"


def agent_run_evaluable(result: dict[str, Any]) -> bool:
    """Normal completion, token-budget abort, or audited review-dependency
    recovery. Genuine infrastructure errors and interruptions stay excluded.
    """
    return (
        result.get("run_status") == "completed"
        or (
            result.get("run_status") == "aborted"
            and result.get("termination_reason") == "token_limit_reached"
        )
        or review_dependency_recovery_valid(result)
    )


def can_evaluate_patch(result: dict[str, Any]) -> bool:
    """Nur einen vorhandenen final exportierten Patch an SWE-bench übergeben."""
    patch = result.get("patch")
    return agent_run_evaluable(result) and isinstance(patch, str) and bool(patch.strip())


def no_patch_result_eligible(result: dict[str, Any]) -> bool:
    """Kein exportierter Patch nach regulärem Ende/Tokenbudget-Abbruch.

    Ungültige oder fehlerhafte Läufe werden nie nachträglich zu einem
    wissenschaftlichen Misserfolg umgedeutet. Keine offizielle Bewertung
    erfinden und bereits bestehende Bewertungen nicht überschreiben.
    """
    if not agent_run_evaluable(result):
        return False
    patch = result.get("patch")
    evaluation = result.get("evaluation")
    metrics = result.get("metrics")
    if not (isinstance(patch, str) and not patch.strip()):
        return False
    if not isinstance(evaluation, dict) or not isinstance(metrics, dict):
        return False
    if (evaluation.get("swe_bench_resolved") is not None
            or evaluation.get("official_run_id")
            or evaluation.get("official_report_path")):
        return False
    if evaluation.get("status") not in {"not_evaluated", "no_patch"}:
        return False
    if metrics.get("repair_success") is not None and metrics.get("repair_success") is not False:
        return False
    if evaluation.get("patch_applicable") is True:
        return False
    if result.get("run_status") == "completed" and result.get("error"):
        return False
    # Ein Tokenlimit-Abbruch, bei dem der Patch-Export selbst fehlschlug,
    # ist kein nachgewiesener No-Patch-Versuch.
    if "Patch-Export:" in str(result.get("error") or ""):
        return False
    return True


def classify_no_patch_result(result: dict[str, Any]) -> bool:
    """Kennzeichne einen wertbaren No-Patch-Versuch ohne Harness-Ergebnis.

    Idempotent; verändert keine Agentenmetriken, Protokolle, Run-Status oder
    offiziellen Felder. Liefert False bei ungeeigneten Ergebnissen.
    """
    if not no_patch_result_eligible(result):
        return False
    result["evaluation"]["status"] = "no_patch"
    result["evaluation"]["repair_success_basis"] = "no_patch_submission"
    result["metrics"]["repair_success"] = False
    return True


def no_patch_result_complete(result: dict[str, Any]) -> bool:
    """Erfolgloser Versuch ohne Patch; ausdrücklich KEIN offizielles resolved."""
    evaluation = result.get("evaluation") or {}
    metrics = result.get("metrics") or {}
    return (
        no_patch_result_eligible(result)
        and evaluation.get("status") == "no_patch"
        and evaluation.get("repair_success_basis") == "no_patch_submission"
        and metrics.get("repair_success") is False
    )


def main_study_result_complete(result: dict[str, Any]) -> bool:
    """Offiziell bewertet ODER regulär ohne Patch; niemals Technikfehler."""
    return official_result_complete(result) or no_patch_result_complete(result)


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
