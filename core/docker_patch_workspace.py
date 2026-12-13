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

"""Führt den Agenten-Diff innerhalb des vorbereiteten SWE-bench-/testbed aus.

Das lokale Repository wird niemals über /testbed oder eine Installation gebindet.
Es wird nur der Git-Diff an den neuen, kurzlebigen Container übergeben.
Dadurch bleiben installierte/editable Python-Pakete und C-Erweiterungen erhalten.
"""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path


PATCH_TARGET = "/agent-change.patch"


def prepare_patch_workspace(repository: Path | str, destination: Path, *, apply_patch: bool = True) -> tuple[Path, str]:
    """Schreibt den Diff und liefert das Shell-Preflight für den Container.

    Der lokale Worktree-HEAD muss ein Vorfahr des vorbereiteten image-HEAD sein.
    Zusätzliche SWE-bench-Setup-Commits bleiben unangetastet, damit die
    vorkonfigurierte Testumgebung erhalten bleibt.
    Fehler bei der Vorbereitung erhalten einen eigenständigen Exit-Code (78),
    der als Infrastruktur- statt als Issue-Fehler zu behandeln ist.
    """
    repo = Path(repository).resolve()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo,
        capture_output=True, text=True, check=False, timeout=30,
    )
    if head.returncode != 0:
        raise RuntimeError(f"Lokaler Git-Basis-Commit nicht lesbar: {head.stderr.strip()}")
    expected_head = head.stdout.strip()
    if len(expected_head) != 40 or any(ch not in "0123456789abcdef" for ch in expected_head.lower()):
        raise RuntimeError("Ungültiger Git-Basis-Commit für Docker-Test")

    diff = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--binary", "HEAD", "--", "."],
        cwd=repo, capture_output=True, check=False, timeout=30,
    )
    if diff.returncode != 0:
        raise RuntimeError(f"Git-Diff nicht lesbar: {diff.stderr.decode(errors='replace')[:1000]}")

    destination.mkdir(parents=True, exist_ok=True)
    patch_path = destination / "agent-change.patch"
    patch_path.write_bytes(diff.stdout)

    # bash -lc sieht hier nur fest definierte Befehle und einen validierten SHA.
    setup_script = (
        "set -eu\n"
        "cd /testbed\n"
        "if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then "
        "echo 'INFRA_TESTBED_NO_GIT'; exit 78; fi\n"
        f"if ! git cat-file -e {shlex.quote(expected_head + '^{commit}')} 2>/dev/null; then "
        "echo 'INFRA_TESTBED_BASE_COMMIT_MISSING'; exit 78; fi\n"
        f"if ! git merge-base --is-ancestor {shlex.quote(expected_head)} HEAD; then "
        "echo 'INFRA_TESTBED_WRONG_COMMIT'; exit 78; fi\n"
        f"if [ -s {PATCH_TARGET} ] && [ {1 if apply_patch else 0} -eq 1 ]; then\n"
        f"  if ! git apply --check {PATCH_TARGET}; then "
        "echo 'INFRA_TESTBED_PATCH_NOT_APPLICABLE'; exit 78; fi\n"
        f"  git apply {PATCH_TARGET}\n"
        "fi\n"
    )
    return patch_path, setup_script
