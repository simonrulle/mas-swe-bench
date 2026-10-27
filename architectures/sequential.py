"""Sequentielle Architektur: Analyst -> Coder -> Tester -> END."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from core.agents import analyst_node, coder_node
from core.state import AgentState
from core.test_runner import tester_node


def build_sequential_graph():
    """Ein Coder-Versuch; keine Wiederholung nach fehlgeschlagenen Tests."""
    graph = StateGraph(AgentState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tester", tester_node)

    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "tester")
    graph.add_edge("tester", END)
    return graph.compile()
