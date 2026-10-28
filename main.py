"""Lokaler Architekturvergleich mit dem Calculator-Testfall."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

from architectures.evaluator_optimizer import (
    build_evaluator_optimizer_graph,
)
from architectures.sequential import (
    build_sequential_graph,
)
from architectures.supervisor import (
    build_supervisor_graph,
)
from core.state import AgentState


ISSUE = (
    "Die Funktion divide(a, b) in calculator.py wirft "
    "bei b=0 eine Exception. Laut Anforderung soll sie "
    "stattdessen 0 zurückgeben. Untersuche den "
    "Produktionscode und behebe den Fehler. "
    "Verändere keine Tests."
)


def git(
    repo: Path,
    *args: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


def verify_demo_repo(repo: Path) -> None:
    required = (
        "calculator.py",
        "test_calculator.py",
    )

    for filename in required:
        if not (repo / filename).is_file():
            raise SystemExit(
                f"Fehlende Demo-Datei: {filename}"
            )

    root = git(
        repo,
        "rev-parse",
        "--show-toplevel",
    )

    if (
        root.returncode != 0
        or Path(root.stdout.strip()).resolve() != repo
    ):
        raise SystemExit(
            "Bitte im Git-Repository-Root starten."
        )

    tracked = git(
        repo,
        "ls-files",
        "--error-unmatch",
        *required,
    )

    if tracked.returncode != 0:
        raise SystemExit(
            "Calculator und Test müssen von Git "
            "versioniert sein."
        )

    clean = git(
        repo,
        "status",
        "--porcelain",
        "--",
        *required,
    )

    if clean.returncode != 0 or clean.stdout.strip():
        raise SystemExit(
            "Calculator oder Test hat lokale Änderungen. "
            "Sichere sie oder setze gezielt "
            "calculator.py zurück."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MAS-Vergleich: Calculator-Smoke-Test"
    )

    parser.add_argument(
        "--architecture",
        choices=(
            "sequential",
            "cyclic",
            "supervisor",
        ),
        default="sequential",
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

    args = parser.parse_args()

    if args.max_iterations < 1:
        parser.error(
            "--max-iterations muss mindestens 1 sein"
        )

    if args.max_supervisor_steps < 1:
        parser.error(
            "--max-supervisor-steps muss mindestens 1 sein"
        )

    repo = Path(__file__).resolve().parent

    load_dotenv(repo / ".env")

    verify_demo_repo(repo)

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY fehlt "
            "(Umgebungsvariable oder .env)."
        )

    maximum = (
        1
        if args.architecture == "sequential"
        else args.max_iterations
    )

    if args.architecture == "sequential":
        graph = build_sequential_graph()

    elif args.architecture == "cyclic":
        graph = build_evaluator_optimizer_graph()

    else:
        graph = build_supervisor_graph(
            max_supervisor_steps=args.max_supervisor_steps
        )

    initial_state: AgentState = {
        "messages": [],
        "issue_description": ISSUE,
        "repo_path": str(repo),
        "instance_id": "local-calculator",
        "iteration_count": 0,
        "max_iterations": maximum,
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

    print(
        f"Starte {args.architecture}-Calculator-Lauf "
        f"(max. {maximum} Coder-Versuch/e) ..."
    )

    final_state = graph.invoke(
        initial_state,
        config={
            "recursion_limit": max(
                30,
                3 * args.max_supervisor_steps + 10,
                4 * maximum + 10,
            )
        },
    )

    print("\n=== Ergebnis ===")
    print("Architektur:", args.architecture)
    print(
        "Coder-Versuche:",
        final_state.get("iteration_count", 0),
    )
    print(
        "Supervisor-Schritte:",
        final_state.get("supervisor_steps", 0),
    )
    print(
        "Tests bestanden:",
        final_state.get("tests_passed", False),
    )
    print(
        "Pytest-Exit-Code:",
        final_state.get("test_exit_code"),
    )
    print(
        "Input-Tokens:",
        final_state.get("prompt_tokens", 0),
    )
    print(
        "Output-Tokens:",
        final_state.get("completion_tokens", 0),
    )

    print(
        "\n=== Testausgabe ===\n",
        final_state.get("test_output", ""),
    )

    patch = git(
        repo,
        "diff",
        "--",
        "calculator.py",
    )

    print(
        "\n=== Calculator-Patch ===\n",
        patch.stdout,
    )

    if patch.returncode != 0:
        print(
            "WARNUNG: Git-Diff konnte nicht gelesen werden:",
            patch.stderr,
        )

    print(
        "\nHinweis: Lokaler Teststatus ist kein "
        "offizieller SWE-bench-Resolved-Status."
    )


if __name__ == "__main__":
    main()
