"""Zyklische Architektur: Analyst -> (Coder -> LLM-Reviewer)*.

Der Evaluator im Evaluator–Optimizer-Prinzip ist der gemeinsame LLM-Reviewer.
Korrektheit prüft erst die unabhängige offizielle SWE-bench-Endevaluation.
"""
from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from core.agents import analyst_node, coder_node
from core.limits import MAX_CODER_ATTEMPTS, cyclic_next
from core.reviewer import reviewer_node
from core.state import AgentState


def route_after_review(state: AgentState) -> Literal["coder", "end"]:
    return cyclic_next(state)  # type: ignore[return-value]


def build_evaluator_optimizer_graph():
    graph = StateGraph(AgentState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("coder", coder_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "reviewer")
    graph.add_conditional_edges("reviewer", route_after_review,
                                {"coder": "coder", "end": END})
    return graph.compile()
