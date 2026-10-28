
"""Zyklischer Evaluator-Optimizer: Analyst -> (Coder -> Tester -> Evaluator)*.

Der Evaluator verwendet ausschließlich das tatsächliche lokale Testergebnis.
Ein Coder-Aufruf zählt als ein Reparaturversuch, unabhängig von der Zahl
interner Tool-Aufrufe. Kein OpenAI-gehosteter Agent wird verwendet.
"""
from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from core.agents import analyst_node, coder_node
from core.state import AgentState
from core.test_runner import tester_node


def evaluator_node(state: AgentState) -> dict:
    """Bewertet das lokale Testergebnis.

    tests_passed ist nur der lokale Teststatus,
    NICHT der offizielle SWE-bench-Resolved-Status.
    """
    attempts = state.get("iteration_count", 0)
    maximum = state.get("max_iterations", 3)
    passed = state.get("tests_passed", False)

    if passed:
        reason = "Lokale Tests bestanden; Schleife beendet."
    elif attempts >= maximum:
        reason = f"Versuchslimit ({maximum}) erreicht; Schleife beendet."
    else:
        reason = (
            f"Tests fehlgeschlagen; weiterer Coder-Versuch "
            f"({attempts + 1}/{maximum})."
        )

    print(f"[EVALUATOR] {reason}")

    return {}


def route_after_evaluation(
    state: AgentState,
) -> Literal["coder", "end"]:
    if state.get("tests_passed", False):
        return "end"

    if state.get("iteration_count", 0) >= state.get("max_iterations", 3):
        return "end"

    return "coder"


def build_evaluator_optimizer_graph():
    graph = StateGraph(AgentState)

    graph.add_node("analyst", analyst_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tester", tester_node)
    graph.add_node("evaluator", evaluator_node)

    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "tester")
    graph.add_edge("tester", "evaluator")

    graph.add_conditional_edges(
        "evaluator",
        route_after_evaluation,
        {
            "coder": "coder",
            "end": END,
        },
    )

    return graph.compile()
