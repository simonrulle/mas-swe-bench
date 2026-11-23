
"""Hierarchische Multi-Agent-Architektur mit LLM-Supervisor."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from core.agents import analyst_node, coder_node, make_model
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
- Du darfst den Analysten auch nach einer bereits abgeschlossenen Analyse
  erneut wählen, etwa wenn neue Testfehler, unbekannte Randfälle oder
  widersprüchliche Erkenntnisse eine weitere Ursachenanalyse erfordern.
- Nach einer Codeänderung muss getestet werden; denselben unveränderten
  Patch nicht mehrfach testen.
- Bei invalid_patch ist der Patch technisch ungültig oder fehlt:
  wähle analyst für eine vertiefte Ursachenanalyse oder coder zur Korrektur.
  FINISH ist dann nicht zulässig.
- Bei infrastructure_error liegt ein Problem der Testausführung vor:
  wähle FINISH und verbrauche keine weiteren Coder-Versuche.
- Ein eigenstaendiger Issue-Reproduktionsfall kann vom Analysten vor der
  Reparatur erstellt werden. Pruefe seinen Code auf fachliche Plausibilitaet.
  Schlaegt er nach dem Patch weiterhin fehl, fordere eine Ueberarbeitung an.
  Fehlt er, darf ein plausibler Patch trotzdem akzeptiert werden.
- Bei passed sind NUR die lokalen Regressionstests bestanden, nicht
  automatisch die Issue-Anforderungen. Prüfe deshalb selbst den Git-Patch
  gegen die Issue-Beschreibung. Wenn du einen konkreten Fehler oder eine
  fehlende Anforderung erkennst, wähle analyst zur weiteren Analyse
  oder coder zur Überarbeitung.
- Bei failed sind lokale Tests fehlgeschlagen. Entscheide selbst,
  ob zuerst der analyst die Ursache erneut untersuchen oder der coder
  den Patch unmittelbar korrigieren sollte. FINISH ist dann unzulässig.
- Bei limited waren vorhandene Repository-Tests nicht zuverlässig verfügbar.
  Beurteile Issue-Reproduktion und Patch selbst; stelle limited NIE als
  bestandene Regressionstests dar. FINISH ist nach sorgfältiger Codeprüfung
  trotzdem erlaubt.
- Verwende keine offiziellen SWE-bench-Tests oder Referenzlösungen.
- Wähle FINISH, wenn der getestete Patch nach sichtbarer Prüfung
  plausibel ist. Behaupte nie, das Issue sei offiziell erfolgreich gelöst.
- Es gibt keine Iterations- oder Supervisor-Schritt-Limits. Das zentrale
  Tokenbudget gilt für sämtliche LLM-Aufrufe und wird extern überwacht.

Antworte ausschließlich im geforderten strukturierten Format.
"""


def build_supervisor_graph():
    """Erstellt den hierarchischen LangGraph ohne Supervisor-Schrittlimit."""

    llm = make_model()

    router = llm.with_structured_output(
        SupervisorDecision,
        include_raw=True,
    )

    def supervisor_node(state: AgentState) -> dict:
        attempts = state.get("iteration_count", 0)
        steps = state.get("supervisor_steps", 0)
        last_tested = state.get("last_tested_iteration", 0)
        test_status = state.get("test_status", "not_run")

        next_steps = steps + 1
        raw = None

        # Verbindliche Sicherheitsregeln des lokalen Harness.
        # Der Supervisor kann sie nicht durch Modellantworten umgehen.

        if attempts > last_tested:
            choice: AgentChoice = "tester"
            reason = "Der letzte Coder-Versuch muss getestet werden."

        elif test_status == "infrastructure_error":
            choice = "FINISH"
            reason = "Testinfrastrukturfehler; keine weiteren Coder-Versuche."

        else:
            status = (
                f"Issue:\n{state['issue_description']}\n\n"
                f"Analyst bereits ausgeführt: "
                f"{state.get('analyst_completed', False)}\n"
                f"Bisherige Coder-Versuche: {attempts}\n"
                f"Bisherige Supervisor-Schritte: {steps}\n"
                f"Teststatus: {test_status}\n"
                f"Eigene Issue-Reproduktion vor Patch: "
                f"{state.get('issue_reproduction_baseline', 'not_available')}\n"
                f"Eigene Issue-Reproduktion nach Patch: "
                f"{state.get('issue_reproduction_status', 'not_available')}\n"
                f"Reproduktionsskript:\n"
                f"{str(state.get('issue_reproduction_code') or '(keines)')[:6000]}\n"
                f"Letzter Test erfolgreich: "
                f"{state.get('tests_passed', False)}\n"
                f"Aktueller Git-Patch:\n"
                f"{str(state.get('current_patch') or '(kein Patch)')[:18000]}\n\n"
                f"Letztes Testfeedback (nur reguläre Tests):\n"
                f"{str(state.get('test_output') or '(keines)')[-5000:]}\n\n"
                "Entscheide eigenständig: analyst für erneute Ursachenanalyse, "
                "coder für eine gezielte Überarbeitung oder FINISH nur bei "
                "getestetem, plausibel korrigiertem Patch. Ein fehlgeschlagener "
                "oder ungültiger Patch darf NICHT mit FINISH enden. "
                "Keine offizielle Erfolgsbestätigung behaupten."
            )

            response = router.invoke(
                [
                    ("system", SUPERVISOR_PROMPT),
                    ("human", status),
                ]
            )

            parsed = response.get("parsed")
            raw = response.get("raw")
            # Ohne Token-Metadaten wäre das einzige Ressourcenlimit unwirksam.
            if not isinstance(raw, AIMessage):
                raise RuntimeError("Supervisor-Antwort ohne zählbare LLM-Nutzungsdaten")
            usage = raw.usage_metadata or {}
            record_tokens(
                "supervisor",
                int(usage.get("input_tokens", 0)),
                int(usage.get("output_tokens", 0)),
            )

            if parsed is None:
                raise RuntimeError(
                    "Supervisor lieferte keine gültige Entscheidung: "
                    f"{response.get('parsing_error')}"
                )

            choice = parsed.next_agent
            reason = parsed.reason

            # Weitere harte Routing-Bedingungen. Wiederholte Analysen sind
            # ausdrücklich erlaubt; nur unzulässige Test-/Finish-Wege werden
            # korrigiert. Die Entscheidung nach Testfehlern bleibt beim LLM.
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

            if choice == "tester" and attempts <= last_tested:
                choice = "coder"
                reason = "Aktueller Patch bereits getestet; Coder muss zuerst ändern."

            if (choice == "FINISH"
                and test_status != "limited"
                and not state.get("tests_passed", False)
            ):
                choice = "coder"
                reason = "Tests noch nicht bestanden; weiterer Reparaturversuch."

        print(f"[SUPERVISOR] {choice}: {reason}")

        update = {
            "next_agent": choice,
            "supervisor_steps": next_steps,
            # Nur für das passive Ausführungsprotokoll, nicht für Agentenprompts.
            "supervisor_reason": reason,
        }
        # Das Supervisor-Urteil fließt in den nächsten Coding-Aufruf ein.
        if attempts > 0 and attempts == last_tested and test_status != "infrastructure_error":
            if test_status in ("failed", "invalid_patch") or "Überarbeitungsbedarf" in reason:
                update["review_status"] = "needs_revision"
            else:
                update["review_status"] = (
                    "needs_revision" if choice != "FINISH" else "accepted"
                )
            update["review_feedback"] = reason

        if raw is not None:
            usage = raw.usage_metadata or {}
            update["prompt_tokens"] = (
                state.get("prompt_tokens", 0) + int(usage.get("input_tokens", 0))
            )
            update["completion_tokens"] = (
                state.get("completion_tokens", 0) + int(usage.get("output_tokens", 0))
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
