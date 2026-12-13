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

"""Optionale direkte Agentenmeldungen außerhalb des gemeinsamen Benchmarks.

Im Benchmark schreibt ausschließlich der zentrale Stream-Logger ins Terminal.
Direkt aufgerufene Reviewer/Supervisor (z.B. Vorstudien) behalten ihre
bisherigen Meldungen. Kein Einfluss auf Agentenzustand oder Modellaufrufe.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator


_IN_UNIFIED_STREAM: ContextVar[bool] = ContextVar("mas_unified_console_stream", default=False)


def direct_agent_output_enabled() -> bool:
    """Entscheidet, ob ein Agent unmittelbar ins Terminal schreiben darf.

    Während zentraler Graph-Protokollierung werden solche Direktmeldungen unterdrückt."""
    return not _IN_UNIFIED_STREAM.get()


@contextmanager
def unified_console_stream() -> Iterator[None]:
    """Markiert einen Ausführungskontext für vereinheitlichte Terminalausgaben.

    Setzt die Kontextmarkierung im ``finally`` zuverlässig zurück."""
    token = _IN_UNIFIED_STREAM.set(True)
    try:
        yield
    finally:
        _IN_UNIFIED_STREAM.reset(token)
