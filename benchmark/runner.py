
"""Gemeinsamer lokaler Benchmark-Runner für drei MAS-Architekturen."""

from __future__ import annotations

import argparse
import os
import json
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
    get_patch,
    get_repository_root,
    isolated_worktree,
)
from core.state import AgentState
from core.issue_reproduction import read_reproduction
from core.model_config import model_name as get_model_name, reasoning_effort
from core.docker_test_runner import (
    configure_internal_tests, ensure_docker_test_environment,
)
from core.baseline_tests import prepare_baseline
from benchmark.metrics import TokenLimitExceeded, collect_metrics
from benchmark.results import RESULTS_DIRECTORY, ARCHIVE_DIRECTORY, save_result, archive_result
from benchmark.communication import event_from_update, official_result_complete
from benchmark.test_preflight import load_selection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / "workspace_repos" / "cache"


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


def create_initial_state(
    repository: Path,
    instance: SWEBenchInstance,
) -> AgentState:
    return {
        "messages": [],
        "issue_description": instance.problem_statement,
        "repo_path": str(repository),
        "instance_id": instance.instance_id,
        "iteration_count": 0,
        "current_patch": "",
        "test_output": "",
        "test_exit_code": None,
        "tests_passed": False,
        "test_status": "not_run",
        "regression_test_status": "not_run",
        "regression_raw_status": "not_run",
        "regression_baseline_file": "",
        "internal_repository_tests_available": True,
        "regression_comparison": {},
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
    instance: SWEBenchInstance,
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
    instance_id = instance.instance_id
    model_name = get_model_name()

    # Ergebnisobjekt früh initialisieren: Auch abgebrochene Läufe benötigen
    # Kennzahlen, vollständige Konfiguration und einen persistierten Status.
    result: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": architecture,
        "instance_id": instance_id,
        "benchmark_type": "swe-bench-lite",
        "split": split,
        "repository": instance.repo,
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
            "internal_test_baseline": None,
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
            "regression_raw_status": "not_run",
            "regression_comparison": None,
            "no_new_regressions": None,
            "issue_reproduction_status": "not_available",
            "issue_reproduction_output": "",
            "test_exit_code": None,
            "test_output": "",
            "swe_bench_resolved": None,
            "status": "not_evaluated",
        },
        "run_status": "completed",
        "termination_reason": None,
        "error": None,
        "patch": "",
        "communication_log": {
            "format": "langgraph_node_updates_v1",
            "description": "Agentenwechsel, verkürzte Antworten, Testfeedback und Entscheidungen; keine vollständigen Prompts",
            "events": [],
        },
    }

    print(f"\n[BENCHMARK] Architektur: {architecture}")
    print(f"[BENCHMARK] Instanz: {instance_id}")
    print(f"[BENCHMARK] Basis-Commit: {base_commit[:12]}")

    try:
        source_repository = ensure_repository_cached(instance.repo, CACHE_ROOT)
        base_commit = verify_base_commit(source_repository, instance.base_commit)

        with isolated_worktree(
            source_repository,
            commit=base_commit,
        ) as (repository, actual_commit):
            result["base_commit"] = actual_commit
            print(f"[BENCHMARK] Worktree: {repository}")

            # Automatisch lokales Testziel aus dem unveränderten Basis-Commit
            # ableiten. Kein Zugriff auf offizielle SWE-bench-Bewertungstests.
            configure_internal_tests(instance_id, repository)
            test_environment = ensure_docker_test_environment(instance_id)
            result["configuration"]["internal_test_environment"] = test_environment
            print("[BENCHMARK] Docker-Image:", test_environment["image"])
            baseline_path = None
            if test_environment.get("tests"):
                print("[BENCHMARK] Interne Repository-Tests:", test_environment["tests"])
                try:
                    baseline_path, baseline_data = prepare_baseline(
                        repository, instance_id, actual_commit, test_environment,
                    )
                    result["configuration"]["internal_test_baseline"] = {
                        "status": "available",
                        "path": str(baseline_path),
                        "fingerprint": baseline_data["fingerprint"],
                        "test_count": baseline_data["count"],
                        "preexisting_failures": baseline_data["failed_count"],
                    }
                except (OSError, RuntimeError, ValueError) as exc:
                    # Historische Tests sind manchmal nicht mit dem offiziellen
                    # Image ausführbar. Das ist kein Agentenfehler und darf die
                    # Reparatur nicht vollständig verhindern.
                    reason = f"{type(exc).__name__}: {exc}"
                    result["configuration"]["internal_test_baseline"] = {
                        "status": "unavailable", "reason": reason[-1500:],
                    }
                    print("[BENCHMARK] Repository-Tests eingeschränkt:", reason[-350:])
            else:
                result["configuration"]["internal_test_baseline"] = {
                    "status": "unavailable",
                    "reason": "Kein konventionelles pytest-Testverzeichnis gefunden",
                }
                print("[BENCHMARK] Keine geeigneten Repository-Tests gefunden; "
                      "eigene Issue-Reproduktion bleibt möglich.")

            graph = build_graph(architecture)
            initial_state = create_initial_state(repository, instance=instance)
            initial_state["regression_baseline_file"] = (
                str(baseline_path) if baseline_path is not None else ""
            )
            initial_state["internal_repository_tests_available"] = baseline_path is not None

            final_state: AgentState | None = None
            with collect_metrics(max_total_tokens=max_total_tokens) as collector:
                wall_started = time.perf_counter()
                cpu_started = time.process_time()
                try:
                    # LangGraph hat einen eigenen technischen Rekursionszähler.
                    # Sehr hoch setzen, damit keine praktisch relevante
                    # zusätzliche Schrittobergrenze entsteht. Das Tokenlimit
                    # stoppt nach der letzten gezählten Modellantwort.
                    # values-Streaming erhält abgeschlossene Zustände;
                    # updates liefert dieselben Knotenentscheidungen fürs Log.
                    for mode, payload in graph.stream(
                        initial_state,
                        stream_mode=["updates", "values"],
                        config={"recursion_limit": 2_147_483_647},
                    ):
                        if mode == "values":
                            final_state = payload
                        elif mode == "updates" and isinstance(payload, dict):
                            # Graph-Knotenausgaben passiv erfassen; keine
                            # Nachrichten oder Entscheidungen verändern.
                            for node, update in payload.items():
                                if not isinstance(update, dict):
                                    continue
                                events = result["communication_log"]["events"]
                                events.append(event_from_update(
                                    node, update,
                                    sequence=len(events) + 1,
                                    elapsed_seconds=time.perf_counter() - wall_started,
                                ))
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
                    # True nur wenn die rohen Repository-Tests wirklich grün sind.
                    # "tests_passed" im Graph steht bei vorhandenen Baseline-
                    # Fehlern für "keine neuen Regressionen" plus Issue-Test.
                    "local_tests_passed": (
                        final_state.get("regression_raw_status", "not_run") == "passed"
                        and final_state.get("tests_passed", False)
                    ),
                    "patch_applicable": final_state.get("patch_applicable"),
                    "review_status": final_state.get("review_status", "not_run"),
                    "review_feedback": final_state.get("review_feedback", ""),
                    "test_status": final_state.get("test_status", "not_run"),
                    "regression_test_status": final_state.get("regression_test_status", "not_run"),
                    "regression_raw_status": final_state.get("regression_raw_status", "not_run"),
                    "regression_comparison": final_state.get("regression_comparison"),
                    "no_new_regressions": (final_state.get("regression_comparison") or {}).get("no_new_regressions"),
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


def validate_new_main_run(instance_id: str, architecture: str, split: str) -> None:
    """Schützt die 90 festgelegten Testinstanzen vor versehentlichen Doppelstarts.

    Entwicklerläufe im dev-Split bleiben möglich und werden getrennt archiviert.
    Bei einem unvollständigen Testlauf muss zuerst dessen JSON geprüft werden.
    """
    if split != "test":
        return
    if instance_id not in set(load_selection()):
        raise ValueError(
            f"Hauptuntersuchung: {instance_id} gehört nicht zu den 90 ausgewählten Aufgaben"
        )
    pattern = f"{architecture}__{instance_id}__*.json"
    # Alte flache Archive und neue Unterordner werden gleichermaßen geprüft.
    # Wichtig: Sonst wäre ein zweiter kostenpflichtiger Testlauf nach der
    # Umstellung auf Unterordner irrtümlich wieder möglich.
    candidates = list(RESULTS_DIRECTORY.glob(pattern))
    if ARCHIVE_DIRECTORY.exists():
        candidates.extend(ARCHIVE_DIRECTORY.rglob(pattern))
    for previous in sorted(candidates):
        # Auch nicht vollständig evaluierte Versuche sind kein Freibrief
        # für einen unbemerkten zweiten kostenpflichtigen Durchlauf.
        data = json.loads(previous.read_text(encoding="utf-8"))
        if data.get("split") == "test":
            raise FileExistsError(
                f"Kombination bereits ausgeführt oder begonnen: {previous}. "
                "Vor einer Wiederholung den vorhandenen Versuch prüfen."
            )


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
        "--instance-id", required=True,
        help="Pflichtfeld: SWE-bench-Lite-Instanz (kein lokaler Demo-Modus)",
    )
    parser.add_argument("--split", choices=("auto", "dev", "test"), default="auto")
    parser.add_argument(
        "--no-official-evaluation", action="store_true",
        help="Nur für Entwicklung: offizielle SWE-bench-Bewertung nicht starten",
    )
    args = parser.parse_args()

    if args.max_total_tokens is not None and args.max_total_tokens < 1:
        parser.error("--max-total-tokens muss mindestens 1 sein")

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY fehlt.")
    root = get_repository_root(PROJECT_ROOT)
    if root != PROJECT_ROOT:
        raise SystemExit("Projektverzeichnis ist nicht der Git-Root.")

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
    # Prüfen, bevor ein kostenpflichtiger Agentenlauf gestartet wird.
    validate_new_main_run(args.instance_id, args.architecture, resolved_split)
    base_commit = instance.base_commit

    result = run_benchmark(
        args.architecture,
        base_commit=base_commit,
        instance=instance,
        split=resolved_split,
        max_total_tokens=args.max_total_tokens,
    )

    # Nur nach vollständig beendetem Agentenlauf: offizieller Harness.
    # Seine Ausgaben dürfen niemals in den Agenten-Graphen zurückfließen.
    result_path = RESULTS_DIRECTORY / (
        f"{args.architecture}__{args.instance_id}__{result['run_id']}.json"
    )
    official_evaluation_failed = False
    if (result["run_status"] == "completed" and result.get("patch", "").strip()
            and not args.no_official_evaluation):
        print("\n[BENCHMARK] Starte unabhängige offizielle Abschlussbewertung.", flush=True)
        command = [
            sys.executable, "-m", "benchmark.evaluate_patch",
            "--instance-id", args.instance_id,
            "--architecture", args.architecture,
            "--result-json", str(result_path),
        ]
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if completed.returncode != 0:
            official_evaluation_failed = True
            print("[BENCHMARK] Offizielle Evaluation fehlgeschlagen oder unvollständig. "
                  "Die gespeicherte Agenten-JSON bleibt für eine spätere Wiederholung erhalten.")
        else:
            # Same JSON updated by the independent evaluator, not a new run.
            result = json.loads(result_path.read_text(encoding="utf-8"))
    elif not result.get("patch", "").strip():
        print("[BENCHMARK] Kein Patch vorhanden; offizielle Evaluation entfällt.")

    print("\n=== Benchmark-Zusammenfassung ===")
    metrics = result["metrics"]
    print(
        f"Instanz={result['instance_id']} "
        f"Architektur={result['architecture']} "
        f"Status={result['run_status']} "
        f"Grund={result['termination_reason']} "
        f"Reparaturerfolg={result['evaluation']['swe_bench_resolved']} "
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
    # Nur ein gültiges offizielles Ergebnis (True ODER False) wird für die
    # Hauptuntersuchung archiviert. Null ist ein unvollständiger Versuch.
    officially_evaluated = official_result_complete(result)
    if officially_evaluated:
        try:
            archived_path = archive_result(result_path, dev=(resolved_split == "dev"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            # Never silently lose an officially evaluated benchmark result.
            print(f"[ARCHIV] Fehler beim Bündeln der drei JSON-Berichte: {exc}", file=sys.stderr)
            print(f"[ARCHIV] Original-Ergebnis bleibt erhalten: {result_path}", file=sys.stderr)
            raise SystemExit(5) from exc
        print(f"[ARCHIV] Drei JSON-Berichte im Ordner: {archived_path.parent}")
    else:
        print(f"[ARCHIV] Unvollständiger Lauf bleibt zur Prüfung in: {result_path}")

    if result["run_status"] != "completed":
        raise SystemExit(2)
    if official_evaluation_failed:
        # Das Agentenergebnis ist gespeichert; eine Nachbewertung bleibt möglich.
        raise SystemExit(3)
    if resolved_split == "test" and not officially_evaluated:
        # Auch ohne Patch oder mit --no-official-evaluation nicht als
        # vollständigen Haupterhebungs-Durchlauf melden.
        raise SystemExit(4)


if __name__ == "__main__":
    main()
