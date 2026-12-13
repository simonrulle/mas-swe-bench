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

"""Explizite, nachpruefbare Analysten-Handoffs fuer alle MAS-Architekturen.

Ein Analystenbericht ist eine eigene Zustandsinformation und keine beliebige
AI-Nachricht. Der Verlauf bleibt auch nach einer weiteren Analyse sichtbar.
Keine LLM-Aufrufe, Tools, Laufzeittests oder Repository-Zugriffe.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

ANALYSIS_HANDOFF_POLICY_VERSION = "explicit-history-receipts-v1"
MAX_REPORT_CHARS = 10000
MAX_STORED_REPORTS = 6


def _digest(text: str) -> str:
    """Erzeugt einen kurzen Hash zur eindeutigen Zuordnung eines Handoff-Texts."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _reports(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Liest die gespeicherten Analystenberichte aus dem gemeinsamen State.

    Begrenzt die Historie und unterstützt bei Bedarf ein älteres State-Format."""
    history = state.get("analysis_history") or []
    reports = [dict(item) for item in history if isinstance(item, dict)] if isinstance(history, list) else []
    if reports:
        return reports[-MAX_STORED_REPORTS:]

    # Altes v7-v10-State-Format: nur eine explizite analysis_summary.
    # Keinesfalls irgendeine AIMessage aus messages als Analyse umdeuten.
    legacy = str(state.get("analysis_summary") or "").strip()
    if legacy:
        return [{
            "report_id": "legacy-" + _digest(legacy),
            "invocation": int(state.get("analyst_invocations") or 1),
            "status": "complete",
            "patch_iteration": int(state.get("iteration_count") or 0),
            "summary": legacy[:MAX_REPORT_CHARS],
        }]
    return []


def extract_visible_text(content: Any) -> str:
    """Nimmt echte Textbloecke statt repr(list) aus einer AIMessage.

    Reasoning-/Nichttext-Inhalte werden bewusst nicht in den State kopiert.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                value = part.get("text")
                if isinstance(value, str):
                    texts.append(value)
        return "\n".join(texts)
    return ""


def append_analyst_report(
    state: Mapping[str, Any],
    *,
    final_text: str,
    completed: bool,
) -> list[dict[str, Any]]:
    """Fuegt genau einen abgeschlossenen/fehlenden Analystenbericht an.

    Aufruf am Ende eines echten Analysten-Knotens. Ein nicht abgeschlossener
    Versuch ueberschreibt keine bereits erfolgreich erzeugte Analyse.
    """
    history = _reports(state)
    invocation = int(state.get("analyst_invocations") or 0) + 1
    text = final_text.strip()[:MAX_REPORT_CHARS] if completed else ""
    status = "complete" if text else "incomplete"
    record = {
        "report_id": f"a{invocation}-{_digest(text) if text else 'no-final'}",
        "invocation": invocation,
        "status": status,
        "patch_iteration": int(state.get("iteration_count") or 0),
        "summary": text,
    }
    return (history + [record])[-MAX_STORED_REPORTS:]


@dataclass(frozen=True)
class AnalysisHandoff:
    text: str
    report_ids: tuple[str, ...]
    latest_report_id: str
    latest_attempt_status: str
    receipt: dict[str, Any]


# Analystenberichte werden nachvollziehbar und begrenzt an spätere
# Agenten weitergegeben; der Receipt dokumentiert tatsächlich genutzte Inhalte.
def format_analysis_handoff(
    state: Mapping[str, Any], *, max_chars: int = 12000
) -> AnalysisHandoff:
    """Baut dieselbe eindeutig markierte Analyse fuer Supervisor/Coder/Reviewer.

    Wichtig: neueste gueltige Analyse zuerst, aeltere Befunde nachfolgend.
    Der geloggte Hash beschreibt EXAKT den uebergebenen Text.
    """
    if max_chars < 500:
        raise ValueError("max_chars muss >= 500 sein")
    reports = _reports(state)
    last_status = str(reports[-1].get("status", "unknown")) if reports else "missing"
    valid = [r for r in reports if r.get("status") == "complete" and str(r.get("summary") or "").strip()]
    truncated = False
    if not valid:
        text = (
            "ANALYSESTATUS: KEIN ABGESCHLOSSENER ANALYSTENBERICHT VORHANDEN.\n"
            f"Letzter Analyseversuch: {last_status}.\n"
            "Keine beliebigen Nachrichten anderer Rollen als Analystenbefund behandeln."
        )
        ids: tuple[str, ...] = ()
    else:
        latest = valid[-1]
        header = (
            "ANALYSESTATUS: ABGESCHLOSSENER ANALYSTENBERICHT VORHANDEN.\n"
            f"Gültige Berichte: {len(valid)}; letzter Analyseversuch: {last_status}.\n"
            "Die Berichte sind zu prüfende Arbeitshypothesen, keine Testergebnisse. "
            "Behaupte nicht, es existiere keine Analyse. Wenn etwas ungeklärt "
            "ist, benenne die konkrete Lücke im vorhandenen Bericht.\n"
        )
        parts = [header]
        used = len(header)
        included: list[str] = []
        for index, report in enumerate(reversed(valid)):
            rid = str(report.get("report_id", "unknown"))
            section_header = (
                f"\n{'AKTUELLER' if index == 0 else 'FRÜHERER'} ANALYSTENBERICHT "
                f"[{rid}], Code-Patch-Versuch {report.get('patch_iteration', 0)}:\n"
            )
            available = max_chars - used - len(section_header)
            if available < 100:
                break
            raw = str(report["summary"])
            summary = raw[:available]
            if len(summary) < len(raw):
                truncated = True
                if available > 45:
                    summary = summary[:-37] + "\n[BERICHT AUS PLATZGRÜNDEN GEKÜRZT]"
            parts.extend((section_header, summary))
            used += len(section_header) + len(summary)
            included.append(rid)
        text = "".join(parts)
        ids = tuple(included)
    latest_id = ids[0] if ids else ""
    receipt = {
        "status": "available" if ids else "missing",
        "latest_report_id": latest_id,
        "report_ids_in_prompt": list(ids),
        "last_analyst_attempt_status": last_status,
        "text_chars": len(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "truncated_or_older_omitted": truncated or len(ids) < len(valid),
    }
    return AnalysisHandoff(text, ids, latest_id, last_status, receipt)
