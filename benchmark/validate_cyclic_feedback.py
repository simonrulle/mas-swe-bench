"""Offline-Prüfung der echten zyklischen LangGraph-Steuerung.

Verwendung (aus dem Projekt-Root):
    .venv-wsl/bin/python -m benchmark.validate_cyclic_feedback

Es werden weder OpenAI-API noch Docker, Git, SWE-bench-Harness oder
Repository-Dateien aufgerufen/verändert. Modellantworten und Agentenknoten
werden im Speicher simuliert, die reale LangGraph-Topologie und der echte
Evaluator-/Routing-Code bleiben im Einsatz.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

from langchain_core.messages import AIMessage

from architectures import evaluator_optimizer as cyclic
from benchmark.metrics import TokenLimitExceeded, collect_metrics


@dataclass(frozen=True)
class Scenario:
    name: str
    test_statuses: tuple[str, ...]
    decisions: tuple[bool, ...]
    expected_coder_runs: int
    expected_review_status: str
    expected_model_calls: int


class FakeReviewer:
    def __init__(self, decisions: tuple[bool, ...]):
        self.decisions = decisions
        self.calls = 0

    def invoke(self, messages):
        assert len(messages) == 2, "Der Evaluator soll System- und Issue-Kontext erhalten."
        assert self.calls < len(self.decisions), (
            "Unerwarteter zusaetzlicher LLM-Review-Aufruf."
        )
        must_revise = self.decisions[self.calls]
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
            "parsed": cyclic.EvaluatorDecision(
                needs_revision=must_revise,
                reason=(
                    "Simulierter konkreter Fehler im Patch"
                    if must_revise else
                    "Keine weiteren konkreten Probleme erkennbar"
                ),
            ),
            "parsing_error": None,
        }


class FakeModel:
    def __init__(self, reviewer: FakeReviewer):
        self.reviewer = reviewer

    def with_structured_output(self, schema, include_raw=False):
        assert schema is cyclic.EvaluatorDecision
        assert include_raw is True
        return self.reviewer


def run_scenario(scenario: Scenario, *, max_total_tokens: int = 500_000):
    """Verwendet echte Graph-Erstellung, Evaluatorentscheidung und Routing."""
    events: list[str] = []
    reviewer = FakeReviewer(scenario.decisions)
    original_evaluator = cyclic.evaluator_node

    def analyst(state):
        events.append("analyst")
        return {
            "issue_reproduction_baseline": "failed",
            "issue_reproduction_code": "assert expected_behavior()",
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
        assert 1 <= attempt <= len(scenario.test_statuses)
        status = scenario.test_statuses[attempt - 1]
        return {
            "test_status": status,
            "tests_passed": status == "passed",
            "test_output": f"Simuliertes lokales Testergebnis: {status}",
            "issue_reproduction_status": (
                "passed" if status == "passed" else "failed"
            ) if status != "infrastructure_error" else "infrastructure_error",
        }

    def evaluator(state):
        events.append("evaluator")
        return original_evaluator(state)

    with ExitStack() as stack:
        for name, replacement in (
            ("analyst_node", analyst),
            ("coder_node", coder),
            ("tester_node", tester),
            ("evaluator_node", evaluator),
            ("make_model", lambda: FakeModel(reviewer)),
        ):
            stack.enter_context(patch.object(cyclic, name, replacement))

        # Der echte LangGraph kompiliert und laeuft. Nur die externen
        # Agenten-/Testaktionen und die Modellantwort werden simuliert.
        graph = cyclic.build_evaluator_optimizer_graph()
        initial_state = {
            "issue_description": "Ein repräsentatives, simuliertes Python-Issue",
            "repo_path": "/tmp/nicht-benutzt",
            "instance_id": "offline-routing-validation",
            "messages": [],
            "iteration_count": 0,
            "test_status": "not_run",
            "review_status": "not_run",
            "review_feedback": "",
            "current_patch": "",
        }

        with collect_metrics(max_total_tokens=max_total_tokens) as collector:
            try:
                final = graph.invoke(initial_state, config={"recursion_limit": 100})
            except TokenLimitExceeded:
                return events, reviewer.calls, collector.snapshot(), None, True
            metrics = collector.snapshot()

    return events, reviewer.calls, metrics, final, False


def main() -> int:
    scenarios = (
        Scenario(
            name="Negatives Review trotz bestandener Tests erzwingt zweite Coding-Runde",
            test_statuses=("passed", "passed"),
            decisions=(True, False),
            expected_coder_runs=2,
            expected_review_status="accepted",
            expected_model_calls=2,
        ),
        Scenario(
            name="Fehlgeschlagene lokale Tests erzwingen Revision trotz LLM-Akzeptanz",
            test_statuses=("failed", "passed"),
            decisions=(False, False),
            expected_coder_runs=2,
            expected_review_status="accepted",
            expected_model_calls=2,
        ),
        Scenario(
            name="Ungültiger Patch erzwingt Revision ohne vorzeitige Akzeptanz",
            test_statuses=("invalid_patch", "passed"),
            decisions=(False,),
            expected_coder_runs=2,
            expected_review_status="accepted",
            expected_model_calls=1,
        ),
        Scenario(
            name="Infrastrukturfehler beendet den Graph ohne Reparatur-Endlosschleife",
            test_statuses=("infrastructure_error",),
            decisions=(),
            expected_coder_runs=1,
            expected_review_status="not_run",
            expected_model_calls=0,
        ),
    )

    failures = 0
    for scenario in scenarios:
        try:
            events, llm_calls, metrics, state, aborted = run_scenario(scenario)
            assert not aborted, "Unerwartetes Tokenlimit erreicht"
            assert state is not None
            assert events[0] == "analyst"
            assert events.count("analyst") == 1
            assert events.count("coder") == scenario.expected_coder_runs
            assert events.count("tester") == scenario.expected_coder_runs
            assert events.count("evaluator") == scenario.expected_coder_runs
            assert state["iteration_count"] == scenario.expected_coder_runs
            assert state["review_status"] == scenario.expected_review_status
            assert llm_calls == scenario.expected_model_calls
            assert metrics["model_calls"] == scenario.expected_model_calls
            for i in range(1, len(events), 3):
                assert events[i:i+3] == ["coder", "tester", "evaluator"], events
            print(f"[OK] {scenario.name}")
            print(f"     Ablauf: {' -> '.join(events)}")
        except Exception as exc:
            failures += 1
            print(f"[FEHLER] {scenario.name}: {type(exc).__name__}: {exc}")

    # Das Limit wird nach dem ersten simulierten Review-LLM-Aufruf erreicht.
    # Dadurch darf die eigentlich vorgesehene Revision nicht mehr ausgeführt werden.
    try:
        events, llm_calls, metrics, state, aborted = run_scenario(
            Scenario(
                "Tokenlimit nach negativem Review verhindert weiteren Coder-Aufruf",
                ("passed", "passed"),
                (True, False),
                2, "accepted", 2,
            ),
            max_total_tokens=55,
        )
        assert aborted, "Tokenlimit wurde nicht ausgelöst"
        assert events == ["analyst", "coder", "tester", "evaluator"], events
        assert llm_calls == 1
        assert metrics["total_tokens"] == 60
        print("[OK] Tokenlimit verhindert nach einer Modellantwort weitere Agentenaufrufe")
    except Exception as exc:
        failures += 1
        print(f"[FEHLER] Tokenlimit-Prüfung: {type(exc).__name__}: {exc}")

    print(f"\nErgebnis: {5 - failures}/5 Offline-Prüfungen bestanden.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
