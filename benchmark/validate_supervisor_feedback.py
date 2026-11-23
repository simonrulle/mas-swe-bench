"""Offline-Validierung der ECHTEN hierarchischen LangGraph-Steuerung.

Verwendung aus dem Projektverzeichnis:
    .venv-wsl/bin/python -m benchmark.validate_supervisor_feedback

Keine OpenAI-API, Docker-Container, offiziellen SWE-bench-Tests oder
Repository-Aenderungen: Ausschliesslich die Modellantworten sowie die
Analyst-/Coder-/Tester-Nodes werden durch deterministische Stubs ersetzt.
Die echte Supervisor-Logik und die echten Graph-Kanten bleiben erhalten.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal
from unittest.mock import patch

from langchain_core.messages import AIMessage

from architectures import supervisor as hierarchical
from benchmark.metrics import TokenLimitExceeded, collect_metrics


Decision = Literal["analyst", "coder", "tester", "FINISH"]


@dataclass(frozen=True)
class Scenario:
    name: str
    test_statuses: tuple[str, ...]
    decisions: tuple[Decision, ...]
    expected_events: tuple[str, ...]
    expected_review: str
    expected_model_calls: int


class FakeRouter:
    """Gibt pro Aufruf genau eine vorbereitete Supervisor-Entscheidung aus."""

    def __init__(self, choices: tuple[Decision, ...]) -> None:
        self.choices = choices
        self.calls = 0

    def invoke(self, messages):
        assert len(messages) == 2, "Supervisor braucht System- und Zustandskontext"
        assert self.calls < len(self.choices), (
            "Supervisor rief das Modell unerwartet oft auf; moegliche Endlosschleife"
        )
        choice = self.choices[self.calls]
        self.calls += 1
        return {
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                },
            ),
            "parsed": hierarchical.SupervisorDecision(
                next_agent=choice,
                reason=(
                    "Simulierter Ueberarbeitungsbedarf am Issue"
                    if choice == "coder" and self.calls >= 3
                    else f"Simulierte Supervisor-Entscheidung: {choice}"
                ),
            ),
            "parsing_error": None,
        }


class FakeModel:
    def __init__(self, router: FakeRouter) -> None:
        self.router = router

    def with_structured_output(self, schema, include_raw=False):
        assert schema is hierarchical.SupervisorDecision
        assert include_raw is True
        return self.router


def run_scenario(scenario: Scenario, *, max_total_tokens: int = 500_000):
    """Kompletten Supervisor-Graph mit echten Kontrollflussregeln ausfuehren."""

    events: list[str] = []
    router = FakeRouter(scenario.decisions)

    def analyst(state):
        events.append("analyst")
        return {
            "issue_reproduction_baseline": "failed",
            "issue_reproduction_code": "assert actual_behavior() == expected_behavior()",
        }

    def coder(state):
        events.append("coder")
        attempt = state.get("iteration_count", 0) + 1
        return {
            "iteration_count": attempt,
            "current_patch": f"SIMULIERTER_PATCH_VERSUCH_{attempt}",
            "review_status": "not_run",
        }

    def tester(state):
        events.append("tester")
        attempt = state["iteration_count"]
        assert 1 <= attempt <= len(scenario.test_statuses), (
            f"Coder fuehrte zu unerwartetem Testdurchlauf {attempt}"
        )
        status = scenario.test_statuses[attempt - 1]
        return {
            "test_status": status,
            "tests_passed": status == "passed",
            "test_output": f"Simuliertes Testfeedback: {status}",
            "issue_reproduction_status": (
                "passed" if status == "passed" else
                "infrastructure_error" if status == "infrastructure_error" else
                "failed"
            ),
        }

    with ExitStack() as stack:
        for name, replacement in (
            ("analyst_node", analyst),
            ("coder_node", coder),
            ("tester_node", tester),
            ("make_model", lambda: FakeModel(router)),
        ):
            stack.enter_context(patch.object(hierarchical, name, replacement))

        # Graph-Knoten, Uebergaenge, Prompt-Erzeugung und Supervisorregeln
        # stammen aus der echten Projektimplementierung.
        graph = hierarchical.build_supervisor_graph()
        initial_state = {
            "issue_description": "Simuliertes Issue mit konkret erwarteter Funktion",
            "repo_path": "/tmp/kein-repository-wird-verwendet",
            "instance_id": "offline-supervisor-validation",
            "messages": [],
            "iteration_count": 0,
            "supervisor_steps": 0,
            "last_tested_iteration": 0,
            "analyst_completed": False,
            "test_status": "not_run",
            "tests_passed": False,
            "review_status": "not_run",
            "review_feedback": "",
            "current_patch": "",
        }

        with collect_metrics(max_total_tokens=max_total_tokens) as collector:
            try:
                final = graph.invoke(initial_state, config={"recursion_limit": 100})
            except TokenLimitExceeded:
                return events, router.calls, collector.snapshot(), None, True
            metrics = collector.snapshot()

    return events, router.calls, metrics, final, False


def main() -> int:
    scenarios = (
        Scenario(
            name="Negatives Review nach bestandenen Tests: zweite Coding-Runde",
            test_statuses=("passed", "passed"),
            decisions=("analyst", "coder", "coder", "FINISH"),
            expected_events=("analyst", "coder", "tester", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=4,
        ),
        Scenario(
            name="Fehlgeschlagene Tests: Supervisor fordert erneute Analyse an",
            test_statuses=("failed", "passed"),
            decisions=("analyst", "coder", "analyst", "coder", "FINISH"),
            expected_events=("analyst", "coder", "tester", "analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=5,
        ),
        Scenario(
            name="Ungueltiger Patch: erneut Analyst statt erzwungener Coder",
            test_statuses=("invalid_patch", "passed"),
            decisions=("analyst", "coder", "analyst", "coder", "FINISH"),
            expected_events=("analyst", "coder", "tester", "analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=5,
        ),
        Scenario(
            name="Auch nach erfolgreichen Tests darf der Analyst erneut arbeiten",
            test_statuses=("passed", "passed"),
            decisions=("analyst", "coder", "analyst", "coder", "FINISH"),
            expected_events=("analyst", "coder", "tester", "analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=5,
        ),
        Scenario(
            name="Fehlgeschlagene Tests: vorzeitiges FINISH wird verhindert",
            test_statuses=("failed", "passed"),
            decisions=("analyst", "coder", "FINISH", "FINISH"),
            expected_events=("analyst", "coder", "tester", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=4,
        ),
        Scenario(
            name="Nach erneuter Analyse keine doppelte Testausfuehrung ohne Patch",
            test_statuses=("failed", "passed"),
            decisions=("analyst", "coder", "analyst", "tester", "FINISH"),
            expected_events=("analyst", "coder", "tester", "analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=5,
        ),
        Scenario(
            name="Infrastrukturfehler: kontrollierter Abschluss",
            test_statuses=("infrastructure_error",),
            decisions=("analyst", "coder"),
            expected_events=("analyst", "coder", "tester"),
            expected_review="not_run",
            expected_model_calls=2,
        ),
        Scenario(
            name="Vorzeitiges FINISH und Tester vor erstem Patch abgefangen",
            test_statuses=("passed",),
            decisions=("FINISH", "tester", "FINISH"),
            expected_events=("analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=3,
        ),
    )

    failures = 0
    for scenario in scenarios:
        try:
            events, llm_calls, metrics, state, aborted = run_scenario(scenario)
            assert not aborted, "Unerwartetes Tokenlimit erreicht"
            assert state is not None
            assert events == list(scenario.expected_events), events
            assert state["iteration_count"] == events.count("coder")
            assert state["last_tested_iteration"] == events.count("tester")
            assert state["analyst_completed"] is True
            assert state.get("review_status", "not_run") == scenario.expected_review
            assert llm_calls == scenario.expected_model_calls
            assert metrics["model_calls"] == scenario.expected_model_calls
            assert metrics["total_tokens"] == scenario.expected_model_calls * 60
            assert state["supervisor_steps"] == (len(events) + 1)
            print(f"[OK] {scenario.name}")
            print("     Ablauf: " + " -> ".join(events))
        except Exception as exc:
            failures += 1
            print(f"[FEHLER] {scenario.name}: {type(exc).__name__}: {exc}")

    # Nach dem dritten simulierten Modellaufruf (180 Tokens) greift das
    # Limit: Der Supervisor darf den eigentlich gewaehlten Coder nicht mehr starten.
    try:
        events, llm_calls, metrics, state, aborted = run_scenario(
            Scenario(
                name="Tokenlimit nach negativem Supervisor-Review",
                test_statuses=("passed", "passed"),
                decisions=("analyst", "coder", "coder", "FINISH"),
                expected_events=("analyst", "coder", "tester"),
                expected_review="not_run",
                expected_model_calls=3,
            ),
            max_total_tokens=175,
        )
        assert aborted, "Tokenlimit wurde nicht ausgeloest"
        assert state is None
        assert events == ["analyst", "coder", "tester"], events
        assert llm_calls == 3, llm_calls
        assert metrics["model_calls"] == 3
        assert metrics["total_tokens"] == 180
        print("[OK] Tokenlimit verhindert weitere Supervisor-/Coder-Aktionen")
    except Exception as exc:
        failures += 1
        print(f"[FEHLER] Tokenlimit-Pruefung: {type(exc).__name__}: {exc}")

    print(f"\nErgebnis: {len(scenarios) + 1 - failures}/{len(scenarios) + 1} Offline-Pruefungen bestanden.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
