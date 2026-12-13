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
    """Wählt nach der internen Review zwischen erneuter Codierung und Ende.

    Die Entscheidung folgt den gemeinsamen Grenzen aus ``cyclic_next`` und
    wertet insbesondere Review-Status, Patch-Fortschritt und Versuchsanzahl aus."""
    return cyclic_next(state)  # type: ignore[return-value]


def build_evaluator_optimizer_graph():
    """Erstellt den zyklischen LangGraph aus Analyst, Coder und Reviewer.

    Nach einem einmaligen Analyse-Knoten führt eine bedingte Kante entweder
    zum Coder zurück oder beendet die Ausführung. Gibt den kompilierten Graphen zurück."""
    graph = StateGraph(AgentState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("coder", coder_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "reviewer")
    # Nur diese bedingte Rückkante unterscheidet den Ablauf von der
    # sequenziellen Architektur; Analyst und Reviewer bleiben unverändert.
    graph.add_conditional_edges("reviewer", route_after_review,
                                {"coder": "coder", "end": END})
    return graph.compile()
