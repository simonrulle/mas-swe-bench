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

"""Sequenzielle Architektur: Analyst -> Coder -> LLM-Reviewer -> END."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from core.agents import analyst_node, coder_node
from core.reviewer import reviewer_node
from core.state import AgentState


def build_sequential_graph():
    """Erstellt den fest verdrahteten LangGraph für die Referenzarchitektur.

    Die Knoten Analyst, Coder und Reviewer werden je einmal in dieser Reihenfolge
    ausgeführt; die Review-Rückmeldung löst keine weitere Coding-Runde aus.
    Gibt den kompilierten Graphen zurück."""
    graph = StateGraph(AgentState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("coder", coder_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "reviewer")
    graph.add_edge("reviewer", END)
    return graph.compile()
