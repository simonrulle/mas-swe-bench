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

"""Gemeinsame Analyst- und Coder-Agenten; Tools werden lokal ausgeführt."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from core.state import AgentState
from core.analysis_handoff import (
    append_analyst_report, format_analysis_handoff, extract_visible_text,
)
from core.model_config import make_chat_model
from core.tools import RepositoryTools
from core.limits import (
    MAX_MODEL_ROUNDS_PER_AGENT, MAX_TOOL_CALLS_PER_AGENT, MAX_IDENTICAL_TOOL_CALLS,
    MAX_TOOL_HISTORY_ROUNDS, TOOL_RESULT_CHAR_LIMITS, AGENT_FINALIZATION_RESERVE,
)
from core.context_window import bounded_tool_result, recent_round_messages

from benchmark.metrics import (
    record_agent_start, record_tool, record_tokens, current_agent_soft_token_limit,
)


Role = Literal["analyst", "coder"]


ANALYST_PROMPT = """Du bist der Analyst einer Python-Code-Reparatur.

ZIEL: Benenne wahrscheinliche Fehlerursache, betroffene Produktionsdateien,
konkreten Reparaturplan und die aus der Issue-Beschreibung ableitbaren Randfälle.
Nutze ausschließlich lesende Repository-Tools und tatsächliche Codebelege.
Erfinde keine Dateiinhalte. Keine Tests, Docker-Kommandos oder
SWE-bench-Referenzlösungen anfordern oder ausführen.

VORGEHEN: Mit search_code eingrenzen; nur notwendige Ausschnitte mit
read_file(file_path, start_line, max_lines) lesen (start_line >= 1,
max_lines 1 bis 200; bevorzugt max_lines=60). Jede Suche mit einer
neuen Hypothese begründen. Wiederhole identische Toolaufrufe nicht.
Nutze maximal wenige gezielte Recherche-Runden. Gib eine reparaturfaehige
Analyse aus, statt breit immer mehr Code zu durchsuchen.
Bei einer NACHANALYSE sind die VORHERIGEN BERICHTE und die aktuelle
SUPERVISOR-FRAGE im Auftrag enthalten. Beantworte die neue Frage gezielt,
nenne uebernommene Befunde und begruendete Korrekturen; keine Vollanalyse
wiederholen, wenn die bisherigen Codebelege ausreichend sind.

ABSCHLUSS: Gib spätestens nach den erforderlichen Codebelegen ein knappes
Ergebnis mit Datei/Funktion, Ursache, Reparaturvorschlag und Unsicherheiten.
Nicht mehr als 20 Modellrunden; der Harness begrenzt Tools zusätzlich.
Alle Toolpfade relativ zum Repository-Root, nie absolute Pfade.
"""

CODER_PROMPT = """Du bist der Coder einer Python-Code-Reparatur.

ZIEL: Behebe das konkrete Issue mit der kleinsten nachvollziehbaren Änderung.
Berücksichtige Analyse, aktuellen Repository-Code und die LETZTE konkrete
LLM-Reviewer-Anweisung, falls vorhanden. Der Reviewer kann selbst erzeugte Verhaltenstests in Docker ausführen,
aber hat keinen Zugriff auf offizielle SWE-bench-Bewertungstests.

VORGEHEN:
- Falls eine Analystenstrategie vorliegt, nutze sie als Ausgangspunkt und
  prüfe vor allem die genannte Produktionsdatei. Falls der Supervisor dich
  ohne vorherige Analyse beauftragt, grenze die Ursache selbst gezielt ein.
  Beginne keine unnötige wiederholte Vollanalyse.
- Übernimm auch die WARNUNGEN, GÜLTIGKEITSGRENZEN und Randfälle des Analysten.
  Vergleiche vor dem Editieren Plan und mögliche Auswirkungen auf andere
  Funktionen, Konfigurationen und bisheriges Verhalten. Wenn der vorgeschlagene
  Eingriff über den Issue-Geltungsbereich hinausgeht, engere ihn ein.
- Überprüfe vor dem Abschluss den gesamten tatsächlichen Diff gegen alle
  konkreten Analysten-Einschränkungen. Wenn du bewusst abweichst, begründe
  die Abweichung mit Codebeleg; ignoriere Warnungen nicht stillschweigend.
- Prüfe den Vorschlag durch hoechstens zwei gezielte Lese-/Suchrunden
  (start_line >= 1, max_lines bevorzugt 60), dann implementiere den Patch.
  Weitere Suche nur bei belegtem Widerspruch.
- Relevante Stellen mit search_code und read_file gezielt finden; keine
  unveränderten großen Dateien wiederholt lesen.
- Nur notwendigen Produktionscode ändern, keine Tests/Testkonfiguration.
- Für kleine Änderungen replace_text mit exakt einmal vorhandenem old_text;
  für größere Änderungen apply_patch als gültigen Unified Diff verwenden.
- Nach einem fehlerhaften Patch-Toolaufruf aktuelle Stelle erneut lesen.
  Gleichen fehlerhaften Diff nicht wiederholt einreichen.
- Am Ende get_git_diff prüfen; keine weiteren Tools ohne konkreten Grund.

ABSCHLUSS: Berichte geänderte Dateien und kurz den Zusammenhang zum Issue.
Keine Behauptung, Laufzeittests oder SWE-bench seien bestanden.
Du darfst selbst KEINE Tests ausführen; nach deiner Antwort prüft ein
Reviewer/Tester den Patch anhand von Code und selbst erzeugten Prüffällen.

WICHTIG: Alle Toolpfade relativ zum Repository-Root, keine absoluten Pfade.
Bei Unified Diff benötigen Kontextzeilen führende Leerzeichen;
read_file-Zeilennummern gehören nicht zum Quelltext.
Maximal 20 Modellrunden; der Harness beendet wiederholte Tools zusätzlich.
"""


def make_model() -> ChatOpenAI:
    """Eine einzige, zentral konfigurierte OpenAI-Modellinstanz pro Agentenaufruf."""
    return make_chat_model()


def _tools_for_role(repo_path: str, role: Role, instance_id: str) -> list[BaseTool]:
    """Erstellt ausschließlich die für Analyst oder Coder zugelassenen Werkzeuge.

    Der Analyst erhält nur lesende Repository-Tools, während der Coder
    zusätzlich Dateien ändern und einen Git-Diff abrufen darf."""
    tools = RepositoryTools(repo_path).build()

    allowed = {
        "list_files",
        "read_file",
        "search_code",
    }

    if role == "coder":
        allowed |= {
            "apply_patch",
            "replace_text",
            "get_git_diff",
        }

    selected = [entry for entry in tools if entry.name in allowed]
    return selected


def _usage(message: AIMessage) -> tuple[int, int]:
    """Liest die Eingabe- und Ausgabetokens einer erhaltenen Modellantwort.

    Fehlende Nutzungsdaten werden als Nullen zurückgegeben und anschließend
    durch die zentrale Metrikprüfung erkannt."""
    usage = message.usage_metadata or {}

    return (
        int(usage.get("input_tokens", 0)),
        int(usage.get("output_tokens", 0)),
    )


def _tool_result(
    tool: BaseTool,
    arguments: dict[str, Any],
) -> str:
    """Führt ein vom LLM angefordertes Werkzeug lokal aus.

    Kürzt die Rückgabe für den Modellkontext und übersetzt Werkzeugausnahmen
    in eine ``ERROR:``-Rückmeldung für das Agentenprotokoll."""
    try:
        result = tool.invoke(arguments)
        return bounded_tool_result(tool.name, str(result), TOOL_RESULT_CHAR_LIMITS)

    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def run_agent(
    state: AgentState,
    role: Role,
    *,
    model: ChatOpenAI | None = None,
) -> dict[str, Any]:
    """Führt genau einen Analysten- oder Coder-Knotenaufruf aus.

    Baut einen rollenabhängigen LLM-Prompt mit explizitem Analyse-Handoff,
    Supervisor-Auftrag und Review-Feedback. Bearbeitet die Modellantworten
    einschließlich zugelassener lokaler Tool-Aufrufe unter den definierten
    Runden- und Werkzeuglimits. Jede abgeschlossene Modellantwort fließt
    in die zentrale Metrikerfassung ein; ein globaler Tokenlimit-Abbruch
    wird an den Benchmark-Runner weitergereicht.

    Beim Analysten wird ein Bericht im gemeinsamen State abgelegt. Beim
    Coder werden die tatsächlichen Worktree-Änderungen als vollständiger
    Git-Patch in ``current_patch`` übernommen; die Topologie entscheidet
    anschließend über weitere Knotenausführungen.

    Args:
        state: Aktueller gemeinsamer LangGraph-Zustand.
        role: ``analyst`` oder ``coder``.
        model: Optionales injiziertes Sprachmodell, z. B. für Tests.

    Returns:
        Partielle State-Aktualisierung einschließlich Nachrichten und
        rollenspezifischer Analyse- oder Patchdaten."""


    repo_path = str(
        Path(state["repo_path"]).resolve(strict=True)
    )

    record_agent_start(role)
    tools = _tools_for_role(repo_path, role, state.get("instance_id", ""))
    tool_by_name = {
        tool.name: tool
        for tool in tools
    }

    base_model = model or make_model()
    llm = base_model.bind_tools(tools)

    system = SystemMessage(
        content=(
            ANALYST_PROMPT
            if role == "analyst"
            else CODER_PROMPT
        )
    )

    # Nur abgeschlossene, rollen-echte Analystenberichte verwenden.
    # Niemals eine beliebige letzte AIMessage (z.B. Reviewer/Coder) als
    # Analystenbericht interpretieren. Aeltere Befunde bleiben erhalten.
    # Agentenkommunikation: fertige Analystenberichte werden aus dem State
    # explizit in den Prompt übernommen, nicht blind aus allen Messages.
    handoff = format_analysis_handoff(state, max_chars=14000)
    analyst_summary = handoff.text
    supervisor_assignment = str(state.get("supervisor_reason") or "").strip()[:2500]
    if supervisor_assignment:
        supervisor_assignment = (
            "AKTUELLER AUFTRAG DES SUPERVISORS "
            "(Begründung für DIESEN Agentenaufruf):\n"
            + supervisor_assignment
        )
    else:
        supervisor_assignment = "Kein spezifischer Supervisor-Auftrag (regulaerer Workflow)."

    followup_note = (
        "Erneute Analyse nur mit einer neuen, klar benannten Frage. "
        "Liefere eine konkrete Strategie anhand des sichtbaren Codes.\n"
        if role == "analyst" and state.get("analyst_completed", False)
        else ""
    )

    task = HumanMessage(
        content=(
            f"Issue:\n{state['issue_description']}\n\n"
            "Alle Dateipfade für Tools sind RELATIV "
            "zum Repository-Root.\n"
            f"Repository: {repo_path}\n\n"
            "EXPLIZITE ANALYSTENBERICHTE UND DEREN HERKUNFT:\n"
            f"{analyst_summary}\n\n"
            f"{supervisor_assignment}\n\n"
            "Letztes Bewertungsfeedback zur Issue-Erfüllung:\n"
            f"{str(state.get('review_feedback') or '(noch keines)')[-5000:]}\n\n"
            "Der Reviewer kann anschließend eigene isolierte Verhaltenstests ausführen.\n"
            f"{followup_note}"
            "Untersuche den aktuellen Repository-Zustand "
            "und bearbeite die Aufgabe."
        )
    )

    # Tool-Dialoge sind pro Modellrunde vollständig gepaart. Nur die letzten
    # Runden gehen als Kontext in den nächsten Modellaufruf; das Audit-Protokoll
    # "emitted" enthält weiterhin ALLE tatsächlich ausgeführten Nachrichten.
    history_rounds: list[list[BaseMessage]] = []
    emitted: list[BaseMessage] = [task]

    input_tokens = 0
    output_tokens = 0
    tool_calls_used = 0
    identical_calls: dict[str, int] = {}
    finished_normally = False
    final_analysis_text = ""
    soft_limit = current_agent_soft_token_limit()

    for _round in range(MAX_MODEL_ROUNDS_PER_AGENT):
        conversation: list[BaseMessage] = [system, task] + recent_round_messages(
            history_rounds, keep_rounds=MAX_TOOL_HISTORY_ROUNDS
        )

        # Vor der letzten Runde oder bei hohem Agentenverbrauch nur noch
        # eine Abschlussantwort OHNE weitere Toolaufrufe zulassen.
        finalization = (
            _round == MAX_MODEL_ROUNDS_PER_AGENT - 1
            or input_tokens + output_tokens >= soft_limit - AGENT_FINALIZATION_RESERVE
            or tool_calls_used >= MAX_TOOL_CALLS_PER_AGENT
        )
        if finalization:
            conversation.append(HumanMessage(content=(
                "Schließe JETZT ohne Tools ab. Als Analyst: konkrete bisherige "
                "Fehlerhypothese und Reparaturanweisung mit Quellenstellen. "
                "Als Coder: nenne tatsächlich durchgeführte Änderungen; "
                "falls noch kein Patch existiert, gib dies offen an. "
                "Behaupte keine Testerfolge."
            )))
            reply = base_model.invoke(conversation)
        else:
            reply = llm.invoke(conversation)

        if not isinstance(reply, AIMessage):
            raise TypeError("Erwartet wurde eine AIMessage")

        in_tok, out_tok = _usage(reply)
        input_tokens += in_tok
        output_tokens += out_tok
        # Zentraler Tokenzähler für H2/H3; kann nach dieser Modellantwort
        # einen globalen Tokenlimit-Abbruch auslösen.
        record_tokens(role, in_tok, out_tok)

        batch: list[BaseMessage] = [reply]
        emitted.append(reply)

        if not reply.tool_calls:
            finished_normally = True
            if role == "analyst":
                final_analysis_text = extract_visible_text(reply.content)[:10000]
            history_rounds.append(batch)
            break

        for call in reply.tool_calls:
            name = call["name"]
            call_key = name + ":" + repr(sorted((call.get("args") or {}).items()))
            identical_calls[call_key] = identical_calls.get(call_key, 0) + 1
            tool_calls_used += 1
            tool = tool_by_name.get(name)

            if finalization:
                result = "ERROR: Abschlussrunde ohne Tools; kein weiterer Aufruf ausgeführt."
            elif tool_calls_used > MAX_TOOL_CALLS_PER_AGENT:
                result = "ERROR: Toolbudget erschöpft; schließe deine Antwort ab."
            elif identical_calls[call_key] > MAX_IDENTICAL_TOOL_CALLS:
                result = "ERROR: Identischer Toolaufruf wiederholt; schließe ohne weitere Wiederholung ab."
            elif tool is None:
                result = f"ERROR: Tool {name!r} ist für {role} nicht freigegeben"
            else:
                result = _tool_result(tool, call.get("args", {}))

            record_tool(name, result)

            if name in {"apply_patch", "replace_text"} and str(result).lstrip().startswith("ERROR:"):
                print(f"[PATCH-FEHLER] {str(result)[:700]}")

            if os.getenv("MAS_DEBUG_TOOLS") == "1":
                print(f"[TOOL] {name} -> {str(result)[:300]}")

            feedback = ToolMessage(content=result, tool_call_id=call["id"], name=name)
            batch.append(feedback)
            emitted.append(feedback)

        history_rounds.append(batch)

    if not finished_normally:
        # Kontrollierter Abbruch dieser Agenten-INVOKATION, statt die nächste
        # LLM-Antwort ungeplant unbegrenzt anzufordern.
        limit_note = AIMessage(content=(
            f"Agent {role}: Tool-/Modellrundenlimit erreicht; "
            "nur bisher ausgeführte Änderungen werden berücksichtigt."
        ))
        emitted.append(limit_note)

    result: dict[str, Any] = {
        "messages": emitted,
        "analysis_receipt": {**handoff.receipt, "recipient": role,
                             "supervisor_assignment_included": bool(state.get("supervisor_reason"))},
    }

    if role == "analyst":
        history = append_analyst_report(
            state, final_text=final_analysis_text, completed=finished_normally
        )
        result["analysis_history"] = history
        if history[-1]["status"] == "complete":
            result["analysis_summary"] = history[-1]["summary"]

    # Die vollständige Patchversion wird zusätzlich zum gemeinsamen
    # Repository-Worktree in den AgentState für den Reviewer übergeben.
    if role == "coder":
        diff_tool = next(
            t for t in tools
            if t.name == "get_git_diff"
        )

        # Vollständigen Patch sichern: das Tool-Ausgabelimit darf NUR den
        # LLM-Kontext kürzen, niemals den tatsächlich eingereichten Diff.
        new_patch = str(diff_tool.invoke({}))
        if new_patch.lstrip().startswith("ERROR:"):
            raise RuntimeError(f"Git-Patch konnte nicht gelesen werden: {new_patch[:300]}")
        previous_attempts = state.get("iteration_count", 0)
        unchanged = previous_attempts > 0 and new_patch == state.get("current_patch", "")
        result["current_patch"] = new_patch
        result["stagnant_patch_count"] = (
            state.get("stagnant_patch_count", 0) + 1 if unchanged else 0
        )

        result["iteration_count"] = (
            state.get("iteration_count", 0) + 1
        )

    return result


def analyst_node(state: AgentState) -> dict[str, Any]:
    """Startet einen Analystendurchlauf mit dem gemeinsamen Agenten-Executor.

    Gibt State-Änderungen einschließlich Analysebericht und Nachrichten zurück."""
    return run_agent(state, "analyst")


def coder_node(state: AgentState) -> dict[str, Any]:
    """Ein Coding-Durchlauf; erneute Aufrufe steuert ausschließlich die Topologie."""
    return run_agent(state, "coder")
