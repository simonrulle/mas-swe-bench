"""Lokaler Calculator-Smoke-Test für die sequentielle LangGraph-Architektur.

Aufruf im Projektordner: python main.py
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from architectures.sequential import build_sequential_graph
from core.state import AgentState

from dotenv import load_dotenv

load_dotenv()

ISSUE = (
    "Die Funktion divide(a, b) in calculator.py wirft bei b=0 eine Exception. "
    "Laut Anforderung soll sie stattdessen 0 zurückgeben. "
    "Untersuche den Produktionscode und behebe den Fehler. "
    "Verändere keine Tests."
)


def verify_demo_repo(repo: Path) -> None:
    """Verhindert unklare Diffs und Änderungen an nicht versionierten Testdateien."""
    required = ("calculator.py", "test_calculator.py")
    for filename in required:
        if not (repo / filename).is_file():
            raise SystemExit(f"Fehlende Demo-Datei: {filename}")

    inside = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=repo,
        capture_output=True, text=True, check=False,
    )
    if inside.returncode != 0 or Path(inside.stdout.strip()).resolve() != repo:
        raise SystemExit("Starte die Demo im Wurzelverzeichnis eines Git-Repositories.")

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *required], cwd=repo,
        capture_output=True, text=True, check=False,
    )
    if tracked.returncode != 0:
        raise SystemExit("calculator.py und test_calculator.py müssen in Git getrackt sein.")

    clean = subprocess.run(
        ["git", "status", "--porcelain", "--", *required], cwd=repo,
        capture_output=True, text=True, check=False,
    )
    if clean.returncode != 0 or clean.stdout.strip():
        raise SystemExit("Calculator/Test sind nicht sauber. Änderungen zuerst sichern oder zurücksetzen.")


def main() -> None:
    repo = Path(__file__).resolve().parent
    verify_demo_repo(repo)
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY fehlt. Lade ihn sicher als Umgebungsvariable.")

    initial_state: AgentState = {
        "messages": [],
        "issue_description": ISSUE,
        "repo_path": str(repo),
        "instance_id": "local-calculator",
        "iteration_count": 0,
        "max_iterations": 1,
        "current_patch": "",
        "test_output": "",
        "test_exit_code": None,
        "tests_passed": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_cost_usd": 0.0,
        "supervisor_steps": 0,
    }
    print("Starte sequentiellen Calculator-Lauf ...")
    final_state = build_sequential_graph().invoke(initial_state)
    print("\n=== Ergebnis ===")
    print("Coder-Versuche:", final_state.get("iteration_count"))
    print("Tests bestanden:", final_state.get("tests_passed"))
    print("Pytest-Exit-Code:", final_state.get("test_exit_code"))
    print("Input-Tokens:", final_state.get("prompt_tokens"))
    print("Output-Tokens:", final_state.get("completion_tokens"))
    print("\n=== Testausgabe ===\n", final_state.get("test_output", ""))
    print("\n=== Git-Patch ===\n", final_state.get("current_patch", ""))
    print("\nHinweis: Lokaler Teststatus ist kein offizieller SWE-bench-Resolved-Status.")


if __name__ == "__main__":
    main()
