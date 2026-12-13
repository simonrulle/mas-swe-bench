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

"""Deterministische Kontextbegrenzung für lokale Tool-Dialoge.

Bewahrt die ursprüngliche Aufgabe und nur vollständige jüngste Tool-Runden.
Keine LLM-Zusammenfassung und keine Änderung am Repository-Zustand.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def recent_round_messages(rounds: Sequence[Sequence[T]], *, keep_rounds: int) -> list[T]:
    """Gibt zusammenhängende AI/ToolMessage-Batches zurück (keine losen ToolMessages)."""
    if keep_rounds < 1:
        raise ValueError("keep_rounds muss >= 1 sein")
    return [message for group in rounds[-keep_rounds:] for message in group]


def bounded_tool_result(name: str, raw: str, limits: dict[str, int]) -> str:
    """Begrenzt Tool-Ausgaben, ohne die tatsächlichen Ergebnisse zu verändern."""
    limit = limits.get(name, limits["default"])
    if limit < 150:
        raise ValueError("Toolgrenze zu klein")
    if len(raw) <= limit:
        return raw
    return (raw[:limit] + f"\n[TOOL-AUSGABE GEKUERZT: {len(raw)} Zeichen; "
            "bei Bedarf gezielt kleineren Abschnitt lesen/suchen]")
