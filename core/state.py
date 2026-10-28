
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

    # Reparaturversuche
    iteration_count: int
    max_iterations: int

    # Aktueller Code-Patch
    current_patch: str

    # Lokale Testergebnisse
    test_output: str
    test_exit_code: int | None
    tests_passed: bool
    last_tested_iteration: int

    # Offizieller Benchmark-Status (separat vom lokalen Test)
    is_resolved: bool

    # Modellverbrauch
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float

    # Hierarchische Architektur
    supervisor_steps: int
    analyst_completed: bool
    next_agent: Literal[
        "analyst",
        "coder",
        "tester",
        "FINISH",
    ]
