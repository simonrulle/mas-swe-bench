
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
from core.model_config import make_chat_model
from core.tools import RepositoryTools
from core.issue_reproduction import submit_reproduction, read_reproduction

from benchmark.metrics import record_agent_start, record_tool, record_tokens


Role = Literal["analyst", "coder"]


ANALYST_PROMPT = """
Du analysierst einen Python-Fehler in einem Repository.

Untersuche relevante Dateien mit deinen Lesewerkzeugen.
Du darfst nichts verändern.

Erkläre:
- die wahrscheinliche Fehlerursache,
- die betroffenen Dateien,
- eine konkrete Reparaturstrategie.

Stütze dich auf den tatsächlichen Code.
Erfinde keine Dateiinhalte.

Wenn Informationen fehlen, nutze die bereitgestellten Tools.
Versuche vor der Reparatur die Issue-Anforderung durch ein kleines selbst
entworfenes Python-Skript zu reproduzieren. Nutze submit_issue_reproduction
mit ausfuehrbarem Python-Code, der die erwartete Funktionalitaet prueft
(z. B. mit assert oder einem klaren Exception-Check). Ein hilfreicher
Test soll vor der Reparatur fehlschlagen und nach einer Korrektur bestehen.
Du darfst dabei weder vorhandene Tests veraendern noch SWE-bench-Testpatches
oder Referenzloesungen benutzen. Wenn sich das Issue nicht verlaesslich
reproduzieren laesst, benenne diese Unsicherheit; erzwinge keinen beliebigen
Fehlschlag durch absichtlich falsche Assertions.

Lokalisiere relevante Stellen zunächst mit search_code. Lies danach
gezielte Ausschnitte mit read_file(file_path, start_line, max_lines),
statt große Dateien vollständig oder mehrfach einzulesen.

WICHTIGE PFADREGELN:
- Alle Dateipfade sind relativ zum Repository-Root.
- Verwende niemals absolute Pfade.
- Für das Wurzelverzeichnis verwende subdirectory=".".
"""


CODER_PROMPT = """
Du reparierst einen Fehler in einem Python-Repository.

Lies nur relevante Ausschnitte der Quelldateien. Nutze search_code
und read_file(file_path, start_line, max_lines) gezielt, um bereits
gelesene lange Abschnitte nicht unnötig erneut zu übertragen.
Berücksichtige die Analyse, einen etwaigen eingefrorenen Issue-
Reproduktionsfall und das jüngste Testfeedback. Ist die eigenstaendige
Reproduktion nach dem Patch weiterhin fehlgeschlagen, untersuche die
konkrete Abweichung. Die Reproduktion darf NICHT vom Coder geaendert werden.

Ändere ausschließlich notwendigen Produktionscode.
Für kleine, lokalisierte Änderungen nutze vorzugsweise
replace_text(file_path, old_text, new_text). old_text muss EXAKT einmal
im aktuellen Dateiinhalt vorkommen. Uebernimm ihn ohne Zeilennummern,
aber mit der richtigen Einrückung aus einem aktuellen read_file-Ausschnitt.
Für umfangreichere Änderungen kannst du apply_patch (Unified Diff) nutzen.

Bearbeite keine Tests, keine Testkonfiguration
und keine geschützten Dateien.

Prüfe deine Änderungen mit get_git_diff.

Wenn apply_patch fehlschlägt, wiederhole NICHT denselben oder nahezu
identischen Diff. Lies den aktuellen relevanten Dateiinhalt erneut und
nutze fuer die betroffene Stelle replace_text. Bei replace_text-Fehlern
korrigiere old_text anhand des aktuellen Quellcodes statt zu raten.

Führe selbst keine Tests aus.
Der lokale LangGraph-Harness startet sie nach deinem Reparaturversuch.

Beschreibe zum Schluss kurz, was du geändert hast.

Behaupte niemals, Tests seien bestanden,
solange kein echtes Testergebnis vorliegt.

WICHTIGE PFADREGELN:
- Alle Dateipfade sind relativ zum Repository-Root.
- Verwende niemals absolute Pfade.
- Für das Wurzelverzeichnis verwende subdirectory=".".

WICHTIGE PATCHREGEL:
Bei Unified Diffs benötigen unveränderte Kontextzeilen
ein führendes Leerzeichen.
Die von read_file angezeigten Zeilennummern und Trennstriche
sind NICHT Teil des Dateiinhalts und dürfen nicht im Patch stehen.
"""


def make_model() -> ChatOpenAI:
    """Eine einzige, zentral konfigurierte OpenAI-Modellinstanz pro Agentenaufruf."""
    return make_chat_model()


def _tools_for_role(repo_path: str, role: Role, instance_id: str) -> list[BaseTool]:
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
    if role == "analyst":
        @tool
        def submit_issue_reproduction(code: str) -> str:
            """Pruefe ein eigenes Python-Issue-Beispiel auf dem Basis-Commit.

            code ist ein vollstaendiges Python-Skript mit Assertions ueber das
            erwartete Verhalten aus dem Issue. Es wird nur in isoliertem Docker
            ausgefuehrt und nie Teil des Patches. Der erste auf der Baseline
            fehlgeschlagene Test wird fuer alle spaeteren Iterationen eingefroren.
            """
            return submit_reproduction(repo_path, instance_id, code)

        # Instanzkennzeichen wird von run_agent beim Aufbau uebergeben.
        selected.append(submit_issue_reproduction)
    return selected


def _usage(message: AIMessage) -> tuple[int, int]:
    usage = message.usage_metadata or {}

    return (
        int(usage.get("input_tokens", 0)),
        int(usage.get("output_tokens", 0)),
    )


def _tool_result(
    tool: BaseTool,
    arguments: dict[str, Any],
) -> str:
    try:
        result = tool.invoke(arguments)
        return str(result)[:16000]

    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def run_agent(
    state: AgentState,
    role: Role,
    *,
    model: ChatOpenAI | None = None,
) -> dict[str, Any]:
    """Modell-Tool-Schleife ohne Rundenlimit; das zentrale Tokenbudget begrenzt sie."""

    repo_path = str(
        Path(state["repo_path"]).resolve(strict=True)
    )

    record_agent_start(role)
    tools = _tools_for_role(repo_path, role, state.get("instance_id", ""))
    tool_by_name = {
        tool.name: tool
        for tool in tools
    }

    llm = (model or make_model()).bind_tools(tools)

    system = SystemMessage(
        content=(
            ANALYST_PROMPT
            if role == "analyst"
            else CODER_PROMPT
        )
    )

    analyst_summary = "(noch keine Analyse)"

    # Der erneut eingesetzte Analyst sieht ebenfalls die letzte
    # Agentenantwort; Erstaufrufe bleiben in allen Architekturen unverändert.
    if role == "coder" or (role == "analyst" and state.get("analyst_completed", False)):
        for prior in reversed(state.get("messages", [])):
            if (
                isinstance(prior, AIMessage)
                and not prior.tool_calls
                and prior.content
            ):
                analyst_summary = str(prior.content)[:6000]
                break

    followup_note = (
        "Erneute Analyse: Verwende die letzte Agentenantwort und das "
        "aktuelle Testfeedback zur vertieften Ursachenanalyse. "
        "Liefere eine konkrete Strategie fuer den naechsten Coder-Versuch. "
        "Bereits eingefrorene Issue-Reproduktionstests bleiben unveraendert.\n"
        if role == "analyst" and state.get("analyst_completed", False)
        else ""
    )

    repro = read_reproduction(repo_path)
    repro_context = (
        f"Eigener eingefrorener Issue-Test (auf Basis-Commit fehlgeschlagen):\n"
        f"{repro['code'][:5000]}\n"
        f"Ausgabe auf Basis-Commit:\n{str(repro.get('baseline_output', ''))[:1800]}"
        if repro else "(noch keine eigenstaendige Reproduktion vorhanden)"
    )

    task = HumanMessage(
        content=(
            f"Issue:\n{state['issue_description']}\n\n"
            "Alle Dateipfade für Tools sind RELATIV "
            "zum Repository-Root.\n"
            f"Repository: {repo_path}\n\n"
            "Bisherige Analyse bzw. letzte Agentenantwort:\n"
            f"{analyst_summary}\n\n"
            "Letztes Bewertungsfeedback zur Issue-Erfüllung:\n"
            f"{str(state.get('review_feedback') or '(noch keines)')[-5000:]}\n\n"
            f"Eigenstaendige Issue-Reproduktion:\n{repro_context}\n\n"
            "Letztes Testfeedback:\n"
            f"{str(state.get('test_output') or '(noch keine Tests)')[-8000:]}\n"
            f"{followup_note}"
            "Untersuche den aktuellen Repository-Zustand "
            "und bearbeite die Aufgabe."
        )
    )

    conversation: list[BaseMessage] = [
        system,
        task,
    ]

    emitted: list[BaseMessage] = [task]

    input_tokens = 0
    output_tokens = 0

    while True:

        reply = llm.invoke(conversation)

        if not isinstance(reply, AIMessage):
            raise TypeError(
                "Erwartet wurde eine AIMessage"
            )

        in_tok, out_tok = _usage(reply)

        input_tokens += in_tok
        output_tokens += out_tok

        record_tokens(role, in_tok, out_tok)

        conversation.append(reply)
        emitted.append(reply)

        if not reply.tool_calls:
            break

        for call in reply.tool_calls:
            name = call["name"]
            tool = tool_by_name.get(name)

            if tool is None:
                result = (
                    f"ERROR: Tool {name!r} ist für "
                    f"{role} nicht freigegeben"
                )
            else:
                result = _tool_result(
                    tool,
                    call.get("args", {}),
                )

            record_tool(name, result)

            if name in {"apply_patch", "replace_text"} and str(result).lstrip().startswith("ERROR:"):
                print(f"[PATCH-FEHLER] {str(result)[:700]}")

            if os.getenv("MAS_DEBUG_TOOLS") == "1":
                print(
                    f"[TOOL] {name} -> "
                    f"{str(result)[:300]}"
                )

            feedback = ToolMessage(
                content=result,
                tool_call_id=call["id"],
                name=name,
            )

            conversation.append(feedback)
            emitted.append(feedback)

    result: dict[str, Any] = {
        "messages": emitted,
        "prompt_tokens": (
            state.get("prompt_tokens", 0)
            + input_tokens
        ),
        "completion_tokens": (
            state.get("completion_tokens", 0)
            + output_tokens
        ),
    }

    if role == "coder":
        diff_tool = next(
            t for t in tools
            if t.name == "get_git_diff"
        )

        result["current_patch"] = _tool_result(
            diff_tool,
            {},
        )

        result["iteration_count"] = (
            state.get("iteration_count", 0) + 1
        )

    # Wird beim Abschluss eines Analysten-Schrittes auch im LangGraph-State
    # gespeichert und ist damit spaeter im JSON-Log nachvollziehbar.
    if role == "analyst":
        record = read_reproduction(repo_path)
        if record is not None:
            result["issue_reproduction_baseline"] = record["baseline_status"]
            result["issue_reproduction_code"] = record["code"]
            result["issue_reproduction_baseline_output"] = record.get("baseline_output", "")
    return result


def analyst_node(state: AgentState) -> dict[str, Any]:
    return run_agent(state, "analyst")


def coder_node(state: AgentState) -> dict[str, Any]:
    """Ein Coding-Durchlauf; erneute Aufrufe steuert ausschließlich die Topologie."""
    return run_agent(state, "coder")
