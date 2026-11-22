"""Zyklische Architektur: Analyst -> (Coder -> lokaler Tester -> LLM-Evaluator)*.

Der Evaluator bewertet den Patch gegen die Issue-Beschreibung und lokale
Testresultate. Die offiziellen SWE-bench-Bewertungstests bleiben verborgen.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from benchmark.metrics import record_tokens
from core.agents import analyst_node, coder_node, make_model
from core.state import AgentState
from core.test_runner import tester_node


class EvaluatorDecision(BaseModel):
    needs_revision: bool = Field(
        description="True, falls ein konkreter Zweifel an der Issue-Erfüllung oder ein lokaler Testfehler eine Überarbeitung erfordert."
    )
    reason: str = Field(description="Knappe, konkrete Begründung auf Grundlage des Patches und lokalen Feedbacks.")


EVALUATOR_PROMPT = """
Du bist ein unabhängiger Code-Review-Agent (Evaluator) in einem
Evaluator-Optimizer-System. Beurteile den bisherigen Git-Patch anhand
der Issue-Beschreibung, des sichtbaren Diffs und der regulären lokalen Tests.

Verwende KEINE offiziellen SWE-bench-Bewertungstests und erfinde keine
Tests, Dateiinhalte oder Fehler. Die Referenzlösung ist nicht verfügbar.

Prüfe nachvollziehbar:
- Adressiert die Codeänderung die konkrete Fehlerursache des Issues?
- Gibt es erkennbare Lücken, Randfälle oder fehlerhafte Annahmen?
- Gibt es lokale Testfehler, die eine Überarbeitung erforderlich machen?

Ein vom Analysten erstelltes, auf der Baseline fehlgeschlagenes
Issue-Reproduktionsskript ist nur dann ein brauchbares Signal, wenn es
inhaltlich die Issue-Anforderung trifft. Pruefe deshalb auch dessen Code.
Ein weiterhin fehlgeschlagener Reproduktionsfall erfordert Ueberarbeitung.
Fehlt die Reproduktion, kann eine plausible Loesung trotzdem akzeptiert
werden; benenne dann die verbleibende Unsicherheit.

Bei limited sind reguläre Repository-Tests NICHT verfügbar gewesen.
Bewerte den Patch und ggf. die eigene Reproduktion; benenne die Unsicherheit,
behaupte niemals, die Regressionstests seien bestanden.

Die Aussage 'lokale Tests bestanden' ist KEIN Nachweis einer gelösten
SWE-bench-Aufgabe. Entscheide aufgrund der sichtbaren Codeänderung und
der Issue-Anforderungen, ob ein konkreter Überarbeitungsbedarf besteht.
Wenn keiner erkennbar ist, darfst du die Änderung akzeptieren, aber
behaupte nicht, die offizielle Bewertung wäre erfolgreich.

Formuliere bei needs_revision=True eine konkrete Arbeitsanweisung.
Antworte ausschließlich im angeforderten strukturierten Format.
"""


def evaluator_node(state: AgentState) -> dict:
    """LLM-basierte Codeprüfung statt bloßer Auswertung des Pytest-Exit-Codes."""
    attempts = state.get("iteration_count", 0)
    status = state.get("test_status", "not_run")

    if status == "infrastructure_error":
        return {
            "review_status": "not_run",
            "review_feedback": "Testinfrastruktur fehlgeschlagen; keine weitere Reparatur aufgrund dieses Ergebnisses.",
        }

    if status in ("not_run", "invalid_patch"):
        return {
            "review_status": "needs_revision",
            "review_feedback": (
                "Patch nicht syntaktisch gültig oder noch nicht getestet. "
                + str(state.get("test_output") or "")[-4000:]
            ),
        }

    # Der Patch wurde zuvor durch den lokalen Tester auf Anwendbarkeit geprüft.
    # Ein auf der Baseline fehlgeschlagener eigener Issue-Test kann hier eine
    # Revision erzwingen, selbst wenn die Regressionstests bestanden haben.
    # Auch nach erfolgreichen Regressionstests ist die Issue-Erfüllung offen.
    reviewer = make_model().with_structured_output(EvaluatorDecision, include_raw=True)
    response = reviewer.invoke([
        ("system", EVALUATOR_PROMPT),
        ("human", (
            f"Issue:\n{state['issue_description'][:12000]}\n\n"
            f"Git-Patch:\n{str(state.get('current_patch') or '(kein Patch)')[:20000]}\n\n"
            f"Status lokaler Tests: {status}\n"
            f"Testausgabe:\n{str(state.get('test_output') or '')[-6000:]}\n\n"
            f"Eigener Issue-Reproduktionsfall (nicht offizieller Test):\n"
            f"{str(state.get('issue_reproduction_code') or '(keiner)')[:6000]}\n"
            f"Basisstatus: {state.get('issue_reproduction_baseline', 'not_available')}\n"
            f"Status nach Patch: {state.get('issue_reproduction_status', 'not_available')}\n"
            f"Bisherige Reparaturversuche: {attempts}."
        )),
    ])
    raw = response.get("raw")
    if not isinstance(raw, AIMessage):
        raise RuntimeError("Evaluator-Antwort ohne zählbare LLM-Nutzungsdaten")
    usage = raw.usage_metadata or {}
    record_tokens(
        "evaluator",
        int(usage.get("input_tokens", 0)),
        int(usage.get("output_tokens", 0)),
    )
    parsed = response.get("parsed")
    if parsed is None:
        raise RuntimeError(f"Evaluator-Antwort konnte nicht gelesen werden: {response.get('parsing_error')}")

    needs_revision = (
        parsed.needs_revision
        or status == "failed"
        or state.get("issue_reproduction_status") == "failed"
    )
    reason = str(parsed.reason)[:3000]
    if status == "failed" and not parsed.needs_revision:
        reason += " Lokale Tests fehlgeschlagen; deshalb ist eine Überarbeitung erforderlich."

    print(f"[EVALUATOR] {'ÜBERARBEITEN' if needs_revision else 'AKZEPTIEREN'}: {reason}")
    return {
        "review_status": "needs_revision" if needs_revision else "accepted",
        "review_feedback": reason,
    }


def route_after_evaluation(state: AgentState) -> Literal["coder", "end"]:
    if state.get("test_status") == "infrastructure_error":
        return "end"
    if state.get("test_status") in ("failed", "invalid_patch"):
        return "coder"
    if state.get("review_status") == "needs_revision":
        return "coder"
    return "end"


def build_evaluator_optimizer_graph():
    graph = StateGraph(AgentState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tester", tester_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "tester")
    graph.add_edge("tester", "evaluator")
    graph.add_conditional_edges(
        "evaluator", route_after_evaluation,
        {"coder": "coder", "end": END},
    )
    return graph.compile()
