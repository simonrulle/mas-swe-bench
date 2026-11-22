
"""Gemeinsamer lokaler Benchmark-Runner für drei MAS-Architekturen."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from architectures.evaluator_optimizer import (
    build_evaluator_optimizer_graph,
)
from architectures.sequential import build_sequential_graph
from architectures.supervisor import build_supervisor_graph
from benchmark.dataset import SWEBenchInstance, get_instance
from benchmark.repository import (
    ensure_repository_cached,
    verify_base_commit,
    get_head_commit,
    get_patch,
    get_repository_root,
    isolated_worktree,
)
from core.state import AgentState
from core.issue_reproduction import read_reproduction
from core.model_config import model_name as get_model_name, reasoning_effort
from core.docker_test_runner import ensure_docker_test_environment
from benchmark.metrics import TokenLimitExceeded, collect_metrics
from benchmark.results import save_result


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / "workspace_repos" / "cache"

CALCULATOR_ISSUE = (
    "Die Funktion divide(a, b) in calculator.py wirft "
    "bei b=0 eine Exception. Laut Anforderung soll sie "
    "stattdessen 0 zurückgeben. Untersuche den "
    "Produktionscode und behebe den Fehler. "
    "Verändere keine Tests."
)


def build_graph(architecture: str):
    if architecture == "sequential":
        return build_sequential_graph()

    if architecture == "cyclic":
        return build_evaluator_optimizer_graph()

    if architecture == "supervisor":
        return build_supervisor_graph()

    raise ValueError(
        f"Unbekannte Architektur: {architecture}"
    )


def check_calculator_fixture(repository: Path) -> None:
    """Stellt sicher, dass der Demo-Test zunächst fehlschlägt."""

    required_files = (
        "calculator.py",
        "test_calculator.py",
    )

    for filename in required_files:
        if not (repository / filename).is_file():
            raise RuntimeError(
                f"Datei fehlt im Basis-Commit: {filename}"
            )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "test_calculator.py",
        ],
        cwd=repository,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    if result.returncode != 1:
        raise RuntimeError(
            "Calculator-Fixture hat nicht den erwarteten "
            "fehlgeschlagenen Teststatus.\n"
            f"Exit-Code: {result.returncode}\n"
            f"{result.stdout}\n{result.stderr}"
        )

    if "ZeroDivisionError" not in (
        result.stdout + result.stderr
    ):
        raise RuntimeError(
            "Der Ausgangstest schlägt fehl, aber nicht "
            "mit dem erwarteten ZeroDivisionError.\n"
            f"{result.stdout}\n{result.stderr}"
        )


def create_initial_state(
    repository: Path,
    instance: SWEBenchInstance | None = None,
) -> AgentState:
    return {
        "messages": [],
        "issue_description": (
            instance.problem_statement if instance else CALCULATOR_ISSUE
        ),
        "repo_path": str(repository),
        "instance_id": (instance.instance_id if instance else "local-calculator"),
        "iteration_count": 0,
        "current_patch": "",
        "test_output": "",
        "test_exit_code": None,
        "tests_passed": False,
        "test_status": "not_run",
        "regression_test_status": "not_run",
        "issue_reproduction_baseline": "not_available",
        "issue_reproduction_code": "",
        "issue_reproduction_baseline_output": "",
        "issue_reproduction_status": "not_available",
        "issue_reproduction_output": "",
        "last_tested_iteration": 0,
        "patch_applicable": False,
        "review_status": "not_run",
        "review_feedback": "",
        "is_resolved": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_cost_usd": 0.0,
        "supervisor_steps": 0,
        "analyst_completed": False,
        "next_agent": "analyst",
    }


def run_benchmark(
    architecture: str,
    *,
    base_commit: str,
    instance: SWEBenchInstance | None = None,
    split: str | None = None,
    max_total_tokens: int = 500_000,
) -> dict[str, Any]:
    """Führt genau eine Architektur aus und persistiert auch Abbrüche/Fehler."""
    if max_total_tokens < 1:
        raise ValueError("max_total_tokens muss mindestens 1 sein")

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    instance_id = instance.instance_id if instance else "local-calculator"
    model_name = get_model_name()

    # Ergebnisobjekt früh initialisieren: Auch abgebrochene Läufe benötigen
    # Kennzahlen, vollständige Konfiguration und einen persistierten Status.
    result: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": architecture,
        "instance_id": instance_id,
        "benchmark_type": "swe-bench-lite" if instance else "calculator",
        "split": split if instance else None,
        "repository": instance.repo if instance else None,
        "base_commit": base_commit,
        "model": model_name,
        "configuration": {
            "model": model_name,
            "reasoning_effort": reasoning_effort(),
            "api_endpoint": "responses",
            "orchestration": "local_langgraph",
            "issue_reproduction": "analyst_generated_baseline_test",
            "max_total_tokens": max_total_tokens,
            "internal_test_environment": None,
        },
        "metrics": {
            "repair_success": None,  # Nur aus offizieller SWE-bench-Evaluation.
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "model_calls": 0,
            "duration_seconds": None,  # Verstrichene Graph-Zeit inklusive Wartezeiten.
            "agent_duration_seconds": None,  # Näherung: reine Python-Prozess-CPU-Zeit.
            "agent_duration_measurement": "python_process_cpu_time",
            "coder_attempts": 0,
            "supervisor_steps": 0,
        },
        "evaluation": {
            "local_tests_passed": None,
            "patch_applicable": None,
            "review_status": "not_run",
            "review_feedback": "",
            "test_status": "not_run",
            "regression_test_status": "not_run",
            "issue_reproduction_status": "not_available",
            "issue_reproduction_output": "",
            "test_exit_code": None,
            "test_output": "",
            "swe_bench_resolved": None,
            "status": "not_evaluated" if instance else "local_tests_only",
        },
        "run_status": "completed",
        "termination_reason": None,
        "error": None,
        "patch": "",
    }

    print(f"\n[BENCHMARK] Architektur: {architecture}")
    print(f"[BENCHMARK] Instanz: {instance_id}")
    print(f"[BENCHMARK] Basis-Commit: {base_commit[:12]}")

    try:
        source_repository = PROJECT_ROOT
        if instance is not None:
            source_repository = ensure_repository_cached(instance.repo, CACHE_ROOT)
            base_commit = verify_base_commit(source_repository, instance.base_commit)

        with isolated_worktree(
            source_repository,
            commit=base_commit,
        ) as (repository, actual_commit):
            result["base_commit"] = actual_commit
            print(f"[BENCHMARK] Worktree: {repository}")

            if instance is None:
                check_calculator_fixture(repository)
            else:
                # Bild/Setup erfolgen VOR der gemessenen Agenten-Ausführung.
                # Es werden hier weder SWE-bench-Bewertungstests ausgeführt
                # noch Testpatches oder Referenzpatches an Agenten gegeben.
                test_environment = ensure_docker_test_environment(instance.instance_id)
                result["configuration"]["internal_test_environment"] = test_environment
                print("[BENCHMARK] Interne Repository-Tests:", test_environment["tests"])
                print("[BENCHMARK] Docker-Image:", test_environment["image"])

            graph = build_graph(architecture)
            initial_state = create_initial_state(repository, instance=instance)

            final_state: AgentState | None = None
            with collect_metrics(max_total_tokens=max_total_tokens) as collector:
                wall_started = time.perf_counter()
                cpu_started = time.process_time()
                try:
                    # LangGraph hat einen eigenen technischen Rekursionszähler.
                    # Sehr hoch setzen, damit keine praktisch relevante
                    # zusätzliche Schrittobergrenze entsteht. Das Tokenlimit
                    # stoppt nach der letzten gezählten Modellantwort.
                    # values-Streaming erhält bereits abgeschlossene Zustände
                    # auch bei einem anschließenden Tokenlimit-Abbruch.
                    for state_snapshot in graph.stream(
                        initial_state,
                        stream_mode="values",
                        config={"recursion_limit": 2_147_483_647},
                    ):
                        final_state = state_snapshot
                except TokenLimitExceeded as exc:
                    # Tokenverbrauch der letzten Antwort ist bereits registriert.
                    # Es werden keine weiteren LangGraph-Knoten ausgeführt.
                    result["run_status"] = "aborted"
                    result["termination_reason"] = "token_limit_reached"
                    result["error"] = str(exc)
                except KeyboardInterrupt:
                    result["run_status"] = "aborted"
                    result["termination_reason"] = "user_interrupt"
                except Exception as exc:
                    result["run_status"] = "error"
                    result["termination_reason"] = "graph_error"
                    result["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    result["metrics"].update(collector.snapshot())
                    # Auch ein während des Tool-Dialogs abgebrochener
                    # Coder-Aufruf zählt als begonnener Reparaturversuch.
                    result["metrics"]["coder_attempts"] = max(
                        result["metrics"].get("coder_attempts", 0),
                        collector.agent_invocations_started.get("coder", 0),
                    )
                    result["metrics"]["duration_seconds"] = round(
                        time.perf_counter() - wall_started, 3
                    )
                    result["metrics"]["agent_duration_seconds"] = round(
                        time.process_time() - cpu_started, 3
                    )

            if final_state is not None:
                result["metrics"]["coder_attempts"] = max(
                    result["metrics"].get("coder_attempts", 0),
                    final_state.get("iteration_count", 0),
                )
                result["metrics"]["coder_attempts_completed"] = final_state.get(
                    "iteration_count", 0
                )
                result["metrics"]["supervisor_steps"] = final_state.get(
                    "supervisor_steps", 0
                )
                result["evaluation"].update({
                    "local_tests_passed": final_state.get("tests_passed", False),
                    "patch_applicable": final_state.get("patch_applicable"),
                    "review_status": final_state.get("review_status", "not_run"),
                    "review_feedback": final_state.get("review_feedback", ""),
                    "test_status": final_state.get("test_status", "not_run"),
                    "regression_test_status": final_state.get("regression_test_status", "not_run"),
                    "issue_reproduction_status": final_state.get("issue_reproduction_status", "not_available"),
                    "issue_reproduction_output": final_state.get("issue_reproduction_output", ""),
                    "test_exit_code": final_state.get("test_exit_code"),
                    "test_output": final_state.get("test_output", ""),
                })
                if final_state.get("test_status") == "infrastructure_error":
                    result["run_status"] = "error"
                    result["termination_reason"] = "test_infrastructure_error"

            # Reproduktion und ihr Baseline-Fehlschlag ausserhalb des Git-Patches
            # sichern. Dies gilt auch bei einem Tokenlimit-Abbruch.
            if instance is not None:
                try:
                    repro_record = read_reproduction(repository)
                    if repro_record is not None:
                        result["evaluation"]["issue_reproduction_baseline"] = repro_record["baseline_status"]
                        result["evaluation"]["issue_reproduction_code"] = repro_record["code"]
                        result["evaluation"]["issue_reproduction_baseline_output"] = repro_record.get("baseline_output", "")
                        result["evaluation"]["issue_reproduction_sha256"] = repro_record["sha256"]
                except Exception as exc:
                    result["evaluation"]["issue_reproduction_record_error"] = str(exc)

            # Patch vor dem Löschen des isolierten Worktrees sichern,
            # ausdrücklich auch bei Tokenlimit-Abbruch.
            try:
                result["patch"] = get_patch(repository, actual_commit)
            except Exception as exc:
                if result["run_status"] == "completed":
                    result["run_status"] = "error"
                    result["termination_reason"] = "patch_export_error"
                result["error"] = (
                    (str(result["error"]) + "; ") if result["error"] else ""
                ) + f"Patch-Export: {type(exc).__name__}: {exc}"

    except Exception as exc:
        result["run_status"] = "error"
        result["termination_reason"] = "setup_error"
        result["error"] = f"{type(exc).__name__}: {exc}"

    result["timestamp_completed_utc"] = datetime.now(timezone.utc).isoformat()
    path = save_result(result)
    print(f"[BENCHMARK] Ergebnis gespeichert: {path}")
    print(
        f"[BENCHMARK] Status: {result['run_status']}"
        f" / Grund: {result['termination_reason']}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Einzelner isolierter MAS-Benchmark-Durchlauf"
    )
    parser.add_argument(
        "--architecture",
        choices=("sequential", "cyclic", "supervisor"),
        required=True,
        help="Genau eine Architektur pro Testlauf",
    )
    parser.add_argument(
        "--max-total-tokens", type=int, default=500000,
        help="Gemeinsames Tokenlimit für alle Agenten; letzter LLM-Aufruf darf überschreiten",
    )
    parser.add_argument(
        "--instance-id", default=None,
        help="SWE-bench-Lite-Instanz; ohne Angabe Calculator-Demo",
    )
    parser.add_argument("--split", choices=("auto", "dev", "test"), default="auto")
    args = parser.parse_args()

    if args.max_total_tokens is not None and args.max_total_tokens < 1:
        parser.error("--max-total-tokens muss mindestens 1 sein")

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY fehlt.")
    root = get_repository_root(PROJECT_ROOT)
    if root != PROJECT_ROOT:
        raise SystemExit("Projektverzeichnis ist nicht der Git-Root.")

    instance = None
    resolved_split = None
    if args.instance_id:
        if args.split == "auto":
            try:
                instance = get_instance(args.instance_id, "dev")
                resolved_split = "dev"
            except ValueError as exc:
                if "Instanz nicht gefunden:" not in str(exc):
                    raise
                instance = get_instance(args.instance_id, "test")
                resolved_split = "test"
        else:
            instance = get_instance(args.instance_id, args.split)
            resolved_split = args.split
        print(f"[BENCHMARK] Ermittelter Datensatz-Split: {resolved_split}")
    base_commit = (
        instance.base_commit if instance else get_head_commit(PROJECT_ROOT)
    )

    result = run_benchmark(
        args.architecture,
        base_commit=base_commit,
        instance=instance,
        split=resolved_split,
        max_total_tokens=args.max_total_tokens,
    )

    print("\n=== Benchmark-Zusammenfassung ===")
    metrics = result["metrics"]
    print(
        f"Instanz={result['instance_id']} "
        f"Architektur={result['architecture']} "
        f"Status={result['run_status']} "
        f"Grund={result['termination_reason']} "
        f"Reparaturerfolg={metrics['repair_success']} "
        f"Modellaufrufe={metrics['model_calls']} "
        f"Tokens={metrics['total_tokens']} "
        f"CPU-Zeit={metrics['agent_duration_seconds']}s "
        f"Gesamtzeit={metrics['duration_seconds']}s"
    )
    errors = metrics.get("failed_tool_samples") or []
    if errors:
        last_error = errors[-1]
        print(
            "[BENCHMARK] Letzter Werkzeugfehler: "
            f"{last_error['name']}: {last_error['message'][:500]}"
        )
    if result["run_status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
