
"""Gemeinsamer LangGraph-State für alle drei Architekturen."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # Gemeinsame Nachrichtenhistorie
    messages: Annotated[list[AnyMessage], add_messages]

    # Aufgabe und Repository
    issue_description: str
    repo_path: str
    instance_id: str

    # Reparaturversuche (nur Zähler; keine Iterationsobergrenze)
    iteration_count: int

    # Aktueller Code-Patch
    current_patch: str

    # Lokale Testergebnisse
    test_output: str
    test_exit_code: int | None
    tests_passed: bool
    last_tested_iteration: int
    patch_applicable: bool
    review_status: Literal["not_run", "accepted", "needs_revision"]
    review_feedback: str

    # Vom Analysten erzeugter, auf der Baseline getesteter Reproduktionsfall
    issue_reproduction_baseline: str
    issue_reproduction_code: str
    issue_reproduction_baseline_output: str
    issue_reproduction_status: str  # passed | failed | infrastructure_error | not_available
    issue_reproduction_output: str
    regression_test_status: str
    regression_raw_status: str  # Rohstatus: können historische Fehler enthalten
    regression_baseline_file: str  # vor Agentenlauf eingefrorene Baseline
    internal_repository_tests_available: bool  # False -> begrenzte Prüfung
    regression_comparison: dict  # neue/geänderte/verschwundene Testfälle

    # Offizieller Benchmark-Status (separat vom lokalen Test)
    is_resolved: bool

    # Modellverbrauch
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float

    # Hierarchische Architektur
    supervisor_steps: int
    supervisor_reason: str  # Protokoll; keine Steuerungswirkung
    analyst_completed: bool
    next_agent: Literal[
        "analyst",
        "coder",
        "tester",
        "FINISH",
    ]

    # Statusfehler Klassifizierung
    test_status: Literal[
    "not_run",
    "passed",
    "failed",
    "invalid_patch",
    "infrastructure_error",
    "limited",
    ]