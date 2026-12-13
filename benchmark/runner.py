# =============================================================================
# KI-TRANSPARENZHINWEIS
# -----------------------------------------------------------------------------
# Dieser Quellcode wurde im Rahmen der Masterarbeit
# "Vergleichende Analyse sequenzieller, hierarchischer und zyklischer
# Multi-Agenten-Architekturen zur automatisierten Code-Reparatur"
# unter Zuhilfenahme generativer KI (ChatGPT, OpenAI, GPT-6 Sol) erstellt
# und/oder überarbeitet.
#
# Die KI wurde zur Unterstützung bei der Codegenerierung, Optimierung,
# Fehleranalyse und Dokumentation eingesetzt.
# Die Verantwortung für die Implementierung, Überprüfung und
# Verwendung des Quellcodes liegt beim Verfasser.
# =============================================================================

"""Gemeinsamer lokaler Benchmark-Runner für drei MAS-Architekturen."""

from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
import time
import uuid
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from architectures.evaluator_optimizer import (
    build_evaluator_optimizer_graph,
)
from architectures.sequential import build_sequential_graph
from architectures.supervisor import build_supervisor_graph, SUPERVISOR_PROMPT
from benchmark.dataset import SWEBenchInstance, get_instance
from benchmark.repository import (
    ensure_repository_cached,
    verify_base_commit,
    get_patch,
    get_repository_root,
    isolated_worktree,
)
from core.state import AgentState
from core.analysis_handoff import ANALYSIS_HANDOFF_POLICY_VERSION
from core.review_context import REVIEW_CONTEXT_POLICY_VERSION
from core.agents import ANALYST_PROMPT, CODER_PROMPT
from core.reviewer import REVIEWER_PROMPT
from core.review_test_planner import TEST_DESIGN_PROMPT
from core.test_plan_cache import PLAN_CACHE_POLICY_VERSION
from core.review_test_runner import POLICY_VERSION as REVIEW_TEST_POLICY_VERSION
from core.model_config import model_name as get_model_name, reasoning_effort
from core.limits import (
    GRAPH_RECURSION_LIMIT, MAX_CODER_ATTEMPTS, MAX_ANALYST_INVOCATIONS,
    MAX_SUPERVISOR_STEPS, MAX_MODEL_ROUNDS_PER_AGENT,
    MAX_TOOL_CALLS_PER_AGENT, MAX_IDENTICAL_TOOL_CALLS, REVIEW_PROTOCOL_VERSION,
    MAX_TOOL_HISTORY_ROUNDS, TOOL_RESULT_CHAR_LIMITS,
    MAX_AGENT_INVOCATION_TOKENS, AGENT_INVOCATION_BUDGET_FRACTION,
    AGENT_FINALIZATION_RESERVE, SUPERVISOR_ROUTING_POLICY_VERSION,
    DEFAULT_BENCHMARK_TOKEN_LIMIT,
)
from benchmark.metrics import TokenLimitExceeded, collect_metrics
from benchmark.termination_policy import resolve_termination_reason
from benchmark.review_integrity import (
    CLASSIFICATION_POLICY_VERSION, classify_review_execution, infrastructure_problem,
)
from benchmark.results import RESULTS_DIRECTORY, ARCHIVE_DIRECTORY, save_result, archive_result
from benchmark.communication import (
    event_from_update, official_result_complete, can_evaluate_patch,
    classify_no_patch_result, no_patch_result_complete, main_study_result_complete,
)
from benchmark.terminal import terminal_lines_for_event, terminal_route_after_review
from core.console_output import unified_console_stream
from benchmark.test_preflight import load_selection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / "workspace_repos" / "cache"


def build_graph(architecture: str):
    """Wählt die zur Untersuchungsvariante passende LangGraph-Architektur aus.

    Unterstützt nur ``sequential``, ``cyclic`` und ``supervisor``; für
    unbekannte Architekturen wird ein ``ValueError`` ausgelöst."""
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
    """Initialisiert den gemeinsamen AgentState für genau eine Benchmark-Instanz.

    Übergibt Issue-Text und isolierten Worktree-Pfad und setzt sämtliche
    Analyse-, Patch-, Review- und Steuerungsfelder auf definierte Startwerte."""
    return {
        "messages": [],
        "issue_description": instance.problem_statement,
        "analysis_summary": "",
        "analysis_history": [],
        "analysis_receipt": {},
        "supervisor_reason": "",
        "repo_path": str(repository),
        "instance_id": instance.instance_id,
        "iteration_count": 0,
        "current_patch": "",
        "stagnant_patch_count": 0,
        "reviewed_iteration": 0,
        "analyst_invocations": 0,
        "last_analyzed_reviewed_iteration": 0,
        "last_analyzed_unreviewed_iteration": 0,
        "termination_reason": "",
        "test_status": "not_run",
        "review_test_evidence": {"status": "not_run"},
        "review_test_plan": {},
        "patch_applicable": False,
        "review_status": "not_run",
        "review_feedback": "",
        "review_checks": {},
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
    max_total_tokens: int = DEFAULT_BENCHMARK_TOKEN_LIMIT,
    require_review_tests: bool = False,
) -> dict[str, Any]:
    """Führt genau einen isolierten Architektur-Instanz-Durchlauf aus.

    Erstellt einen frischen Worktree am Basis-Commit, initialisiert den
    gemeinsamen LangGraph-State und misst Tokens, Modellaufrufe sowie
    Bearbeitungsdauer während der Agentenausführung. Speichert auch bei
    Tokenlimit-Abbruch oder Infrastrukturfehlern den letzten vorhandenen
    Git-Patch und sämtliche bis dahin erhobenen Ressourcenkennzahlen.
    Die offizielle SWE-bench-Evaluation folgt separat in ``main``.

    Args:
        architecture: ``sequential``, ``cyclic`` oder ``supervisor``.
        base_commit: Erwarteter Repository-Ausgangscommit.
        instance: Zu bearbeitende SWE-bench-Lite-Instanz.
        split: Dokumentierter Datensatz-Split.
        max_total_tokens: Globales Budget für Modellantworten des MAS.
        require_review_tests: Ob interne Docker-Prüfungen zwingend verfügbar sein müssen.

    Returns:
        Ergebnisdatensatz mit Status, Patch, Review-Befunden und Metriken."""
    if max_total_tokens < 1:
        raise ValueError("max_total_tokens muss mindestens 1 sein")

    # Jeder Architektur-Instanz-Lauf erhält eine eigene ID; Ergebnisse werden
    # nicht zwischen Wiederholungen oder Architekturen überschrieben.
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
            "internal_feedback": "generated_behavior_tests_and_llm_review",
            "review_test_policy_version": REVIEW_TEST_POLICY_VERSION,
            "review_execution_classification_policy_version": CLASSIFICATION_POLICY_VERSION,
            "test_plan_cache_policy_version": PLAN_CACHE_POLICY_VERSION,
            "analysis_handoff_policy_version": ANALYSIS_HANDOFF_POLICY_VERSION,
            "review_test_image_policy": "local_image_required_no_auto_pull",
            "review_test_execution_policy": (
                "fail_on_unavailable" if require_review_tests else "static_fallback_allowed"
            ),
            "review_protocol_version": REVIEW_PROTOCOL_VERSION,
            "supervisor_routing_policy_version": (
                SUPERVISOR_ROUTING_POLICY_VERSION if architecture == "supervisor" else None
            ),
            "review_context_policy_version": REVIEW_CONTEXT_POLICY_VERSION,
            "prompt_sha256": {
                name: hashlib.sha256(content.encode("utf-8")).hexdigest()
                for name, content in {
                    "analyst": ANALYST_PROMPT,
                    "coder": CODER_PROMPT,
                    "reviewer": REVIEWER_PROMPT,
                    "test_designer": TEST_DESIGN_PROMPT,
                    "supervisor": SUPERVISOR_PROMPT,
                }.items()
            },
            "agent_limits": {
                "max_coder_attempts": MAX_CODER_ATTEMPTS,
                "max_analyst_invocations": MAX_ANALYST_INVOCATIONS,
                "max_supervisor_steps": MAX_SUPERVISOR_STEPS,
                "max_model_rounds_per_agent": MAX_MODEL_ROUNDS_PER_AGENT,
                "max_tool_calls_per_agent": MAX_TOOL_CALLS_PER_AGENT,
                "max_identical_tool_calls": MAX_IDENTICAL_TOOL_CALLS,
                "max_tool_history_rounds": MAX_TOOL_HISTORY_ROUNDS,
                "tool_result_char_limits": dict(TOOL_RESULT_CHAR_LIMITS),
                "max_agent_invocation_tokens": MAX_AGENT_INVOCATION_TOKENS,
                "agent_invocation_budget_fraction": AGENT_INVOCATION_BUDGET_FRACTION,
                "agent_finalization_reserve": AGENT_FINALIZATION_RESERVE,
            },
            "max_total_tokens": max_total_tokens,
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
            "patch_applicable": None,
            "review_status": "not_run",
            "review_feedback": "",
            "review_checks": {},
            "review_test_evidence": {"status": "not_run"},
            "test_status": "not_run",
            "review_execution_integrity": "not_run",
            "swe_bench_resolved": None,
            "status": "not_evaluated",
            "review_method": "generated_baseline_patch_tests_plus_llm_review",
        },
        "run_status": "completed",
        "termination_reason": None,
        "error": None,
        "patch": "",
        "communication_log": {
            "format": "langgraph_node_updates_v1",
            "description": "Agentenwechsel, verkürzte Antworten, LLM-Review und Entscheidungen; keine vollständigen Prompts",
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

            # Interne, selbst erzeugte Verhaltenstests dürfen ausschließlich
            # im Reviewer/Tester über getrennte Docker-Container laufen.
            # Offizielle SWE-bench-Bewertungstests erst NACH Graph-Abschluss.
            graph = build_graph(architecture)
            initial_state = create_initial_state(repository, instance=instance)

            final_state: AgentState | None = None
            # Messfenster für H2 (Tokens) und H3 (Modellaufrufe) beginnt vor
            # der Graph-Ausführung; die spätere offizielle Evaluation liegt außerhalb.
            with collect_metrics(max_total_tokens=max_total_tokens) as collector:
                # H4: monotone verstrichene Zeit inklusive LLM-/Docker-Wartezeiten;
                # CPU-Prozesszeit wird getrennt und nicht als H4-Wert erfasst.
                wall_started = time.perf_counter()
                cpu_started = time.process_time()
                try:
                    # Zusätzlich zum Tokenlimit begrenzen wir den Graphen hart.
                    # Werte-Streaming sichert abgeschlossene Zustände fürs Log.
                    pending_review_route = False
                    with unified_console_stream():
                        for mode, payload in graph.stream(
                            initial_state,
                            stream_mode=["updates", "values"],
                            config={"recursion_limit": GRAPH_RECURSION_LIMIT},
                        ):
                            # Vollständig zusammengesetzte State-Snapshots sichern den
                            # zuletzt abgeschlossenen Stand für Status/Review-Metriken.
                            if mode == "values":
                                final_state = payload
                                if pending_review_route and isinstance(payload, dict):
                                    for line in terminal_route_after_review(architecture, payload):
                                        print(line, flush=True)
                                    pending_review_route = False
                            elif mode == "updates" and isinstance(payload, dict):
                                # Nur abgeschlossene Knotenausgaben: keine neuen
                                # Modellaufrufe und keine Änderung des Graph-State.
                                for node, update in payload.items():
                                    if not isinstance(update, dict):
                                        continue
                                    events = result["communication_log"]["events"]
                                    event = event_from_update(
                                        node, update,
                                        sequence=len(events) + 1,
                                        elapsed_seconds=time.perf_counter() - wall_started,
                                    )
                                    events.append(event)
                                    for line in terminal_lines_for_event(event, update, architecture):
                                        print(line, flush=True)
                                    if node == "reviewer" and architecture in ("cyclic", "sequential"):
                                        pending_review_route = True
                # Die Ausnahme stoppt neue Modell-/Graphschritte, verwirft
                # aber weder bereits verbuchte Tokens noch Worktree-Änderungen.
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

            # Der Graph-State dokumentiert Review/Iterationen; diese Daten
            # sind von den unmittelbar gemessenen Ressourcen zu unterscheiden.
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
                    "patch_applicable": final_state.get("patch_applicable"),
                    "review_status": final_state.get("review_status", "not_run"),
                    "review_feedback": final_state.get("review_feedback", ""),
                    "review_checks": final_state.get("review_checks", {}),
                    "review_test_evidence": final_state.get("review_test_evidence", {"status": "not_run"}),
                    "review_test_plan_cache": {
                        "policy_version": final_state.get("review_test_plan", {}).get("policy_version", ""),
                        "status": final_state.get("review_test_plan", {}).get("status", "not_run"),
                        "case_count": len(final_state.get("review_test_plan", {}).get("cases", [])),
                    },
                    "test_status": final_state.get("test_status", "not_run"),
                })
                result["termination_reason"] = resolve_termination_reason(
                    result["run_status"], result["termination_reason"],
                    final_state, architecture, MAX_CODER_ATTEMPTS,
                )
                result["evaluation"]["review_execution_integrity"] = classify_review_execution(final_state)
                # Ein Infrastrukturfehler ist kein fachlicher Patchfehler.
                # Der Graph wird nicht erneut ausgeführt, die LLM-Review bleibt
                # im Audit erhalten, die offizielle Bewertung wird nicht gestartet.
                problem = infrastructure_problem(final_state, strict=require_review_tests)
                if problem and result["run_status"] == "completed":
                    result["run_status"] = "error"
                    result["termination_reason"] = "review_test_infrastructure_error"
                    result["error"] = problem

            # Patch vor dem Löschen des isolierten Worktrees sichern,
            # ausdrücklich auch bei Tokenlimit-Abbruch.
            # Wichtig bei Tokenlimit: Git-Diff des Worktrees ist maßgeblich,
            # selbst wenn die letzte Coder-Node-Aktualisierung ausblieb.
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

    # Ein regulärer No-Patch-Abschluss ist ein gültiger erfolgloser Versuch,
    # auch wenn keine offizielle SWE-bench-Patchprüfung möglich ist.
    # Technische Fehler und Unterbrechungen bleiben ungeklärt.
    classify_no_patch_result(result)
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
    """Orchestriert einen vollständigen Benchmarklauf von der CLI bis zum Archiv.

    Prüft Split und Hauptstudienauswahl, startet genau eine Architektur und
    übergibt einen vorhandenen Patch erst nach Ende des Agentengraphen an den
    offiziellen SWE-bench-Harness. Die offizielle Evaluation gehört nicht zu
    den gemessenen Agentenressourcen."""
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
        "--max-total-tokens", type=int, default=DEFAULT_BENCHMARK_TOKEN_LIMIT,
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
    parser.add_argument(
        "--require-review-image", action="store_true",
        help="Lokales Docker-Testimage verlangen und bei technisch nicht "
             "auswertbaren Review-Tests den Lauf als Infrastrukturfehler "
             "markieren; sonst statischer Fallback möglich",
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
    from core.review_test_runner import check_image
    local_image, image_reason = check_image(args.instance_id)
    if args.require_review_image and local_image is None:
        raise SystemExit("Interne Testumgebung fehlt: " + image_reason)
    if local_image is None:
        print("[REVIEWER-TEST] Kein lokales Testimage: " + image_reason
              + " (Fallback auf statischen Reviewer; im JSON als 'unavailable' erfasst)")
    base_commit = instance.base_commit

    # Ein Benchmarklauf erzeugt zunächst nur ein gespeichertes Agentenergebnis.
    # Über den späteren SWE-bench-Erfolg entscheidet ausschließlich der Harness.
    result = run_benchmark(
        args.architecture,
        base_commit=base_commit,
        instance=instance,
        split=resolved_split,
        max_total_tokens=args.max_total_tokens,
        require_review_tests=args.require_review_image,
    )

    # H1 verwendet die offizielle Patchbewertung; interne Reviewer-Urteile
    # und der technische Run-Status sind davon getrennte Messgrößen.
    # Erst NACH Ende des Agentengraphen: offizieller Harness.
    # Auch nach Tokenbudget-Abbruch wird der letzte exportierte Patch bewertet.
    # Seine Ausgaben dürfen niemals in den Agenten-Graphen zurückfließen.
    result_path = RESULTS_DIRECTORY / (
        f"{args.architecture}__{args.instance_id}__{result['run_id']}.json"
    )
    official_evaluation_failed = False
    if can_evaluate_patch(result) and not args.no_official_evaluation:
        if result["termination_reason"] == "token_limit_reached":
            print("\n[BENCHMARK] Tokenbudget erreicht; bewerte letzten Patch unabhängig "
                  "(Agentenabbruch bleibt erhalten).", flush=True)
        else:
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
        f"Reparaturerfolg={metrics['repair_success']} "
        f"OffiziellResolved={result['evaluation']['swe_bench_resolved']} "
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
    # Offizieller boolescher Erfolg oder eindeutig kein Patch: beides ist
    # wertbar; bei no_patch bleibt swe_bench_resolved ausdrücklich null.
    officially_evaluated = official_result_complete(result)
    without_patch = no_patch_result_complete(result)
    if main_study_result_complete(result):
        try:
            archived_path = archive_result(result_path, dev=(resolved_split == "dev"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            # Keinen vollständig wertbaren Versuch bei Archivproblemen verlieren.
            print(f"[ARCHIV] Fehler beim Archivieren: {exc}", file=sys.stderr)
            print(f"[ARCHIV] Original-Ergebnis bleibt erhalten: {result_path}", file=sys.stderr)
            raise SystemExit(5) from exc
        if without_patch:
            print(f"[ARCHIV] No-Patch-Versuch (ein JSON-Bericht): {archived_path.parent}")
        else:
            print(f"[ARCHIV] Drei JSON-Berichte im Ordner: {archived_path.parent}")
    else:
        print(f"[ARCHIV] Unvollständiger Lauf bleibt zur Prüfung in: {result_path}")

    if official_evaluation_failed:
        # Das Agentenergebnis ist gespeichert; eine Nachbewertung bleibt möglich.
        raise SystemExit(3)
    if officially_evaluated or without_patch:
        # Exit-Code 0 bezeichnet eine erfolgreich abgeschlossene Auswertung,
        # NICHT einen erfolgreichen Patch. No-Patch ist ebenfalls wertbar.
        # Bei Tokenlimit bleiben run_status/termination_reason unverändert.
        return
    if result["run_status"] != "completed":
        raise SystemExit(2)
    if resolved_split == "test":
        # Nur andere Fälle ohne gültigen Abschluss (z. B. übersprungene
        # offizielle Evaluation eines vorhandenen Patches) sind ungeklärt.
        raise SystemExit(4)


if __name__ == "__main__":
    main()
