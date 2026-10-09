from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """
    Der zentrale Zustand, der zwischen allen Agenten weitergereicht wird.
    """
    # Nachrichten-Historie: add_messages sorgt dafür, dass neue 
    # Antworten der Agenten automatisch an die Liste angehängt werden.
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Aufgaben-Kontext aus dem SWE-bench
    issue_description: str     # Beschreibung des Fehlers / GitHub Issue
    repo_path: str             # Pfad zum lokalen Git-Repository
    
    # Code- und Testergebnisse
    current_patch: str         # Der aktuell generierte Code-Unterschied (Git Patch)
    test_output: str           # Die Fehlermeldungen oder Ausgaben von pytest
    
    # Metriken für deine Evaluation (RQ2 & RQ3)
    iteration_count: int       # Zählt, wie oft der Code überarbeitet wurde
    is_resolved: bool          # Welches Ergebnis liefert der Benchmark (True/False)

    # Kosten und Token Tracking
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float