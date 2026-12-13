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

"""Gemeinsamer LangGraph-State für alle drei Architekturen."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # Gemeinsame Nachrichtenhistorie
    """Von LangGraph verwalteter gemeinsamer Zustand der Agentenknoten.

    Die Knoten lesen den aktuellen State und liefern partielle Aktualisierungen.
    ``messages`` nutzt den ``add_messages``-Reducer; die übrigen Schlüssel
    tragen Analyse, Patch, Review-Feedback und Steuerungsinformationen."""
    messages: Annotated[list[AnyMessage], add_messages]

    # Aufgabe und Repository
    issue_description: str
    # Persistierter Analysebefund; alle Rollen sehen dieselben Einschränkungen.
    analysis_summary: str
    analysis_history: list[dict]
    analysis_receipt: dict
    repo_path: str
    instance_id: str

    # Begrenzte Reparaturversuche; harte Grenzen in core/limits.py
    iteration_count: int

    # Aktueller Code-Patch und erkennbare Stagnation zwischen Coding-Runden
    current_patch: str
    stagnant_patch_count: int
    reviewed_iteration: int
    analyst_invocations: int
    # Zuletzt durch den Analysten nachuntersuchte abgelehnte Patch-Version.
    # Verhindert wiederholte Nachanalysen ohne neue Codeaenderung/Review.
    last_analyzed_reviewed_iteration: int
    last_analyzed_unreviewed_iteration: int
    termination_reason: str

    # Einzige interne Reviewer-/Tester-Rückmeldung; getrennt von SWE-bench.
    patch_applicable: bool
    review_status: Literal["not_run", "accepted", "needs_revision"]
    review_feedback: str
    review_checks: dict
    review_test_evidence: dict
    review_test_plan: dict  # Einmaliger testdesigner-Plan je Benchmarklauf, JSON-serialisierbar.
    test_status: Literal[
        "not_run", "unavailable", "invalid_plan", "inconclusive",
        "improvement_observed", "reproduction_unresolved", "regression_detected",
    ]

    # Hierarchische Architektur
    supervisor_steps: int
    supervisor_reason: str  # Protokoll; keine Steuerungswirkung
    supervisor_proposed_agent: str
    supervisor_decision_source: str
    analyst_completed: bool
    next_agent: Literal[
        "analyst",
        "coder",
        "reviewer",
        "FINISH",
    ]

