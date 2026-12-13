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

"""Gemeinsamer einfacher Modellclient fuer alle lokalen LangGraph-Rollen.

OpenAI liefert pro API-Anfrage eine Modellantwort. Alle Agenten und Werkzeuge
werden ausschliesslich vom eigenen Python-/LangGraph-Prozess orchestriert.
Keine OpenAI Agents API, keine gehosteten Werkzeuge, keine Subagent-Delegation.
"""
from __future__ import annotations

import os
from langchain_openai import ChatOpenAI

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_REASONING_EFFORT = "medium"
_ALLOWED_EFFORT = {"low", "medium", "high", "xhigh", "max"}


def model_name() -> str:
    """Liest den verwendeten LLM-Namen aus der Umgebung oder verwendet den Standard."""
    return os.getenv("MODEL_NAME", DEFAULT_MODEL)


def reasoning_effort() -> str:
    """Liest und validiert die konfigurierte Reasoning-Stufe des LLM.

    Ungültige Werte werden mit einem ``ValueError`` abgelehnt."""
    value = os.getenv("MODEL_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
    if value not in _ALLOWED_EFFORT:
        raise ValueError(
            f"Ungültiger MODEL_REASONING_EFFORT: {value!r}; "
            f"erlaubt: {', '.join(sorted(_ALLOWED_EFFORT))}"
        )
    return value


def make_chat_model() -> ChatOpenAI:
    """Normaler Modellaufruf; Function-Calling wird lokal verarbeitet.

    Die Responses API ist die API fuer EINE Modellantwort, NICHT die
    OpenAI Agents API. Built-in tools werden hier NICHT hinzugefuegt.
    """
    return ChatOpenAI(
        model=model_name(),
        use_responses_api=True,
        reasoning={"effort": reasoning_effort()},
        timeout=90,
        max_retries=2,
    )
