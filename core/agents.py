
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
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from core.state import AgentState
from core.tools import RepositoryTools

from benchmark.metrics import record_tool, record_tokens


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

WICHTIGE PFADREGELN:
- Alle Dateipfade sind relativ zum Repository-Root.
- Verwende niemals absolute Pfade.
- Für das Wurzelverzeichnis verwende subdirectory=".".
"""


CODER_PROMPT = """
Du reparierst einen Fehler in einem Python-Repository.

Lies die relevanten Quelldateien.
Berücksichtige die Analyse und das jüngste Testfeedback.

Ändere ausschließlich notwendigen Produktionscode mit
apply_patch (Unified Diff).

Bearbeite keine Tests, keine Testkonfiguration
und keine geschützten Dateien.

Prüfe deine Änderungen mit get_git_diff.

Wenn apply_patch fehlschlägt:
1. Lies den aktuellen Dateiinhalt erneut.
2. Prüfe das Patch-Format.
3. Korrigiere den Patch.
4. Versuche die Anwendung erneut.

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
"""


def make_model() -> ChatOpenAI:
    """Erstellt ausschließlich einen Chat-Modellclient."""
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o"),
        temperature=0,
        timeout=90,
        max_retries=2,
    )


def _tools_for_role(repo_path: str, role: Role) -> list[BaseTool]:
    tools = RepositoryTools(repo_path).build()

    allowed = {
        "list_files",
        "read_file",
        "search_code",
    }

    if role == "coder":
        allowed |= {
            "apply_patch",
            "get_git_diff",
        }

    return [tool for tool in tools if tool.name in allowed]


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
    max_tool_rounds: int = 8,
) -> dict[str, Any]:
    """Führt einen Agenten mit lokaler Modell-Tool-Schleife aus."""

    if max_tool_rounds < 1:
        raise ValueError(
            "max_tool_rounds muss mindestens 1 sein"
        )

    repo_path = str(
        Path(state["repo_path"]).resolve(strict=True)
    )

    tools = _tools_for_role(repo_path, role)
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

    if role == "coder":
        for prior in reversed(state.get("messages", [])):
            if (
                isinstance(prior, AIMessage)
                and not prior.tool_calls
                and prior.content
            ):
                analyst_summary = str(prior.content)[:6000]
                break

    task = HumanMessage(
        content=(
            f"Issue:\n{state['issue_description']}\n\n"
            "Alle Dateipfade für Tools sind RELATIV "
            "zum Repository-Root.\n"
            f"Repository: {repo_path}\n\n"
            "Bisherige Analyse bzw. letzte Agentenantwort:\n"
            f"{analyst_summary}\n\n"
            "Letztes Testfeedback:\n"
            f"{str(state.get('test_output') or '(noch keine Tests)')[-8000:]}\n"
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

    for round_index in range(max_tool_rounds + 1):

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

        if round_index == max_tool_rounds:
            for call in reply.tool_calls:
                feedback = ToolMessage(
                    content=(
                        "ERROR: Tool-Limit erreicht; "
                        "keine Ausführung."
                    ),
                    tool_call_id=call["id"],
                    name=call["name"],
                )

                conversation.append(feedback)
                emitted.append(feedback)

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

    return result


def analyst_node(state: AgentState) -> dict[str, Any]:
    return run_agent(state, "analyst")


def coder_node(state: AgentState) -> dict[str, Any]:

    if (
        state.get("iteration_count", 0)
        >= state.get("max_iterations", 1)
    ):
        return {
            "messages": [
                HumanMessage(
                    content=(
                        "Reparaturlimit erreicht; "
                        "kein weiterer Coder-Aufruf."
                    )
                )
            ]
        }

    return run_agent(state, "coder")
