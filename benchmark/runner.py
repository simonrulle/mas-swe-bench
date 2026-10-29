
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
from benchmark.metrics import collect_metrics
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


def build_graph(
    architecture: str,
    max_supervisor_steps: int,
):
    if architecture == "sequential":
        return build_sequential_graph()

    if architecture == "cyclic":
        return build_evaluator_optimizer_graph()

    if architecture == "supervisor":
        return build_supervisor_graph(
            max_supervisor_steps=max_supervisor_steps
        )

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
    architecture: str,
    max_iterations: int,
    instance: SWEBenchInstance | None = None,
) -> AgentState:
    effective_maximum = (
        1 if architecture == "sequential"
        else max_iterations
    )

    return {
        "messages": [],
        "issue_description": (
            instance.problem_statement if instance else CALCULATOR_ISSUE
        ),
        "repo_path": str(repository),
        "instance_id": (instance.instance_id if instance else "local-calculator"),
        "iteration_count": 0,
        "max_iterations": effective_maximum,
        "current_patch": "",
        "test_output": "",
        "test_exit_code": None,
        "tests_passed": False,
        "last_tested_iteration": 0,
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
    max_iterations: int = 3,
    max_supervisor_steps: int = 12,
) -> dict[str, Any]:
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    print(
        f"\n[BENCHMARK] Architektur: {architecture}"
    )
    print(
        f"[BENCHMARK] Basis-Commit: {base_commit[:12]}"
    )

    source_repository = PROJECT_ROOT
    if instance is not None:
        source_repository = ensure_repository_cached(instance.repo, CACHE_ROOT)
        base_commit = verify_base_commit(source_repository, instance.base_commit)

    with isolated_worktree(
        source_repository,
        commit=base_commit,
    ) as (repository, actual_commit):

        print(
            f"[BENCHMARK] Worktree: {repository}"
        )

        if instance is None:
            check_calculator_fixture(repository)
        else:
            print("[BENCHMARK] SWE-bench: Tests deaktiviert (Docker-Harness folgt).")

        graph = build_graph(
            architecture,
            max_supervisor_steps,
        )

        initial_state = create_initial_state(
            repository,
            architecture,
            max_iterations,
            instance=instance,
        )

        with collect_metrics() as collector:
            started = time.perf_counter()

            final_state = graph.invoke(
                initial_state,
                config={
                    "recursion_limit": max(
                        30,
                        3 * max_supervisor_steps + 10,
                        4 * max_iterations + 10,
                    )
                },
            )

            duration = time.perf_counter() - started
            detailed_metrics = collector.snapshot()

        # Patch muss vor dem Entfernen des Worktrees gesichert werden.
        patch = get_patch(repository, actual_commit)

        result: dict[str, Any] = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "architecture": architecture,
            "instance_id": instance.instance_id if instance else "local-calculator",
            "benchmark_type": "swe-bench-lite" if instance else "calculator",
            "split": split if instance else None,
            "repository": instance.repo if instance else None,
            "base_commit": actual_commit,
            "model": os.getenv("MODEL_NAME", "gpt-4o"),
            "configuration": {
                "max_iterations": (
                    1 if architecture == "sequential" else max_iterations
                ),
                "max_supervisor_steps": (
                    max_supervisor_steps
                    if architecture == "supervisor"
                    else None
                ),
            },
            "metrics": {
                "duration_seconds": round(duration, 3),
                "coder_attempts": final_state.get("iteration_count", 0),
                "supervisor_steps": final_state.get("supervisor_steps", 0),
                "input_tokens": final_state.get("prompt_tokens", 0),
                "output_tokens": final_state.get("completion_tokens", 0),
                "total_tokens": (
                    final_state.get("prompt_tokens", 0)
                    + final_state.get("completion_tokens", 0)
                ),
                **detailed_metrics,
            },
            "evaluation": {
                "local_tests_passed": (
                    final_state.get("tests_passed", False)
                    if instance is None else None
                ),
                "test_exit_code": final_state.get("test_exit_code"),
                "test_output": final_state.get("test_output", ""),
                "swe_bench_resolved": None,
                "status": "not_evaluated" if instance else "local_tests_only",
            },
            "patch": patch,
        }

    path = save_result(result)

    print(
        f"[BENCHMARK] Ergebnis gespeichert: {path}"
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolierter MAS-Benchmark"
    )

    parser.add_argument(
        "--architecture",
        choices=(
            "sequential",
            "cyclic",
            "supervisor",
            "all",
        ),
        default="all",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--max-supervisor-steps",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--instance-id",
        default=None,
        help="SWE-bench-Lite-Instanz; ohne Angabe Calculator-Demo",
    )

    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
    )

    args = parser.parse_args()

    if args.max_iterations < 1:
        parser.error(
            "--max-iterations muss mindestens 1 sein"
        )

    if args.max_supervisor_steps < 1:
        parser.error(
            "--max-supervisor-steps muss mindestens 1 sein"
        )

    if args.instance_id and args.architecture != "sequential":
        parser.error(
            "SWE-bench unterstützt derzeit nur sequential: "
            "cyclic und supervisor benötigen zuerst eine echte Test-Rückmeldung."
        )

    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY fehlt."
        )

    root = get_repository_root(PROJECT_ROOT)

    if root != PROJECT_ROOT:
        raise SystemExit(
            "Projektverzeichnis ist nicht der Git-Root."
        )

    # Einmalig festlegen: alle Architekturen
    # verwenden exakt denselben Basis-Commit.
    instance = (
        get_instance(args.instance_id, args.split)
        if args.instance_id else None
    )
    base_commit = (
        instance.base_commit if instance else get_head_commit(PROJECT_ROOT)
    )

    architectures = (
        ["sequential", "cyclic", "supervisor"]
        if args.architecture == "all"
        else [args.architecture]
    )

    results = []

    for architecture in architectures:
        result = run_benchmark(
            architecture,
            base_commit=base_commit,
            instance=instance,
            split=args.split if instance else None,
            max_iterations=args.max_iterations,
            max_supervisor_steps=args.max_supervisor_steps,
        )

        results.append(result)

    print("\n=== Benchmark-Zusammenfassung ===")

    for result in results:
        metrics = result["metrics"]
        evaluation = result["evaluation"]

        status = (
            "not_evaluated" if result["benchmark_type"] == "swe-bench-lite"
            else str(evaluation["local_tests_passed"])
        )
        print(
            f"{result['architecture']}: "
            f"passed={status}, "
            f"attempts={metrics['coder_attempts']}, "
            f"tokens={metrics['total_tokens']}, "
            f"duration={metrics['duration_seconds']}s"
        )


if __name__ == "__main__":
    main()
