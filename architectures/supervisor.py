
"""Hierarchische Multi-Agent-Architektur mit LLM-Supervisor."""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from core.agents import analyst_node, coder_node
from core.state import AgentState
from core.test_runner import tester_node

from benchmark.metrics import record_tokens


AgentChoice = Literal["analyst", "coder", "tester", "FINISH"]


class SupervisorDecision(BaseModel):
    next_agent: AgentChoice = Field(
        description="Welcher Agent als Nächstes ausgeführt wird."
    )
    reason: str = Field(
        description="Kurze Begründung für die Entscheidung."
    )


SUPERVISOR_PROMPT = """
Du bist Supervisor eines lokalen Multi-Agent-Systems
zur automatischen Reparatur von Python-Code.

Du koordinierst drei Agenten:

- analyst: Untersucht den Fehler und entwickelt eine Strategie.
- coder: Repariert Produktionscode mit gezielten Patches.
- tester: Führt lokale Tests aus.

Du darfst selbst keine Dateien bearbeiten und keine Tests
ausführen. Du entscheidest ausschließlich über den nächsten
Agenten.

Wähle anhand des Zustands den sinnvollsten nächsten Schritt.

Regeln:
- Ein Problem sollte zunächst analysiert werden.
- Nach einer Codeänderung muss getestet werden.
- Wenn Tests fehlschlagen, kann der Coder erneut arbeiten.
- Bei fehlgeschlagenen Tests kann eine erneute Analyse
  hilfreich sein, sofern sie noch nicht stattgefunden hat.
- Wähle FINISH, wenn die Tests bestanden wurden oder
  kein weiterer sinnvoller Reparaturversuch möglich ist.
- Halte dich an die vorgegebenen Limits.

Antworte ausschließlich im geforderten strukturierten Format.
"""


def build_supervisor_graph(
    max_supervisor_steps: int = 12,
):
    """Erstellt den hierarchischen LangGraph."""

    if max_supervisor_steps < 1:
        raise ValueError(
            "max_supervisor_steps muss mindestens 1 sein"
        )

    llm = ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o"),
        temperature=0,
        timeout=90,
        max_retries=2,
    )

    router = llm.with_structured_output(
        SupervisorDecision,
        include_raw=True,
    )

    def supervisor_node(state: AgentState) -> dict:
        attempts = state.get("iteration_count", 0)
        maximum = state.get("max_iterations", 3)
        steps = state.get("supervisor_steps", 0)
        last_tested = state.get("last_tested_iteration", 0)

        next_steps = steps + 1

        # Verbindliche Sicherheitsregeln des lokalen Harness.
        # Der Supervisor kann sie nicht durch Modellantworten umgehen.

        if attempts > last_tested:
            choice: AgentChoice = "tester"
            reason = "Der letzte Coder-Versuch muss getestet werden."

        elif state.get("tests_passed", False):
            choice = "FINISH"
            reason = "Lokale Tests bestanden."

        elif attempts >= maximum:
            choice = "FINISH"
            reason = "Maximale Anzahl an Coder-Versuchen erreicht."

        elif next_steps >= max_supervisor_steps:
            choice = "FINISH"
            reason = "Maximale Anzahl an Supervisor-Schritten erreicht."

        else:
            status = (
                f"Issue:\n{state['issue_description']}\n\n"
                f"Analyst bereits ausgeführt: "
                f"{state.get('analyst_completed', False)}\n"
                f"Coder-Versuche: {attempts}/{maximum}\n"
                f"Supervisor-Schritte: {steps}/{max_supervisor_steps}\n"
                f"Letzter Test erfolgreich: "
                f"{state.get('tests_passed', False)}\n"
                f"Letztes Testfeedback:\n"
                f"{str(state.get('test_output') or '(keines)')[-5000:]}\n\n"
                "Wähle den nächsten Agenten."
            )

            response = router.invoke(
                [
                    ("system", SUPERVISOR_PROMPT),
                    ("human", status),
                ]
            )

            parsed = response.get("parsed")
            raw = response.get("raw")

            if parsed is None:
                raise RuntimeError(
                    "Supervisor lieferte keine gültige Entscheidung: "
                    f"{response.get('parsing_error')}"
                )

            choice = parsed.next_agent
            reason = parsed.reason

            # Weitere harte Routing-Bedingungen.
            if choice == "analyst" and state.get(
                "analyst_completed", False
            ):
                choice = "coder"
                reason = "Analyse bereits abgeschlossen; Coder gewählt."

            if choice == "tester" and attempts == 0:
                choice = (
                    "coder"
                    if state.get("analyst_completed", False)
                    else "analyst"
                )
                reason = "Vor dem ersten Test ist Analyse oder Fix nötig."

            if choice == "FINISH" and attempts == 0:
                choice = (
                    "coder"
                    if state.get("analyst_completed", False)
                    else "analyst"
                )
                reason = "Mindestens ein Reparaturversuch erforderlich."

            if choice == "FINISH" and not state.get(
                "tests_passed", False
            ):
                choice = "coder"
                reason = "Tests noch fehlgeschlagen; weiterer Versuch."

        print(f"[SUPERVISOR] {choice}: {reason}")

        update = {
            "next_agent": choice,
            "supervisor_steps": next_steps,
        }

        # Tokenverbrauch des Supervisor-Modells erfassen.
        if "raw" in locals() and isinstance(raw, AIMessage):
            usage = raw.usage_metadata or {}
            record_tokens(
                "supervisor",
                int(usage.get("input_tokens", 0)),
                int(usage.get("output_tokens", 0)),
            )
            update["prompt_tokens"] = (
                state.get("prompt_tokens", 0)
                + int(usage.get("input_tokens", 0))
            )
            update["completion_tokens"] = (
                state.get("completion_tokens", 0)
                + int(usage.get("output_tokens", 0))
            )

        return update

    def analyst_wrapper(state: AgentState) -> dict:
        result = analyst_node(state)
        result["analyst_completed"] = True
        return result

    def tester_wrapper(state: AgentState) -> dict:
        result = tester_node(state)
        result["last_tested_iteration"] = state.get(
            "iteration_count", 0
        )
        return result

    def route_supervisor(
        state: AgentState,
    ) -> AgentChoice:
        return state.get("next_agent", "FINISH")

    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("analyst", analyst_wrapper)
    graph.add_node("coder", coder_node)
    graph.add_node("tester", tester_wrapper)

    graph.add_edge(START, "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "analyst": "analyst",
            "coder": "coder",
            "tester": "tester",
            "FINISH": END,
        },
    )

    graph.add_edge("analyst", "supervisor")
    graph.add_edge("coder", "supervisor")
    graph.add_edge("tester", "supervisor")

    return graph.compile()
