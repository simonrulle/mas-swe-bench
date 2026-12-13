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

"""Validiert einen Agenten-Patch ohne SWE-bench-Bewertungstests.

Ein technisch anwendbarer Patch belegt NICHT die Lösung des Issues.
Der Vergleich erfolgt ausschließlich gegen den unveränderten Git-Basis-Commit.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PatchValidation:
    applicable: bool
    message: str


def _git(repository: Path, args: list[str], *, env: dict[str, str] | None = None,
         input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """Startet einen begrenzten Git-Prozess im gegebenen Repository.

    Liefert Rückgabecode und Ausgaben, ohne Fehler automatisch zu unterdrücken."""
    return subprocess.run(
        ["git", *args], cwd=repository, env=env, input=input_text,
        text=True, capture_output=True, timeout=30, check=False,
    )


def validate_current_patch(repository: str | Path, base_commit: str = "HEAD") -> PatchValidation:
    """Prüft einen Git-Diff auf Inhalt, Whitespaces und Anwendung auf der Basis.

    Das separate temporäre Git-Indexfile verhindert jede Veränderung des
    Arbeitsverzeichnisses und erlaubt `git apply --cached --check` auf dem
    originalen Commit statt auf den bereits modifizierten Dateien.
    """
    repo = Path(repository).resolve()
    try:
        diff = _git(repo, ["diff", "--no-ext-diff", "--binary", base_commit, "--", "."])
        if diff.returncode != 0:
            return PatchValidation(False, f"Git-Diff fehlgeschlagen: {diff.stderr.strip()[:1500]}")
        if not diff.stdout.strip():
            return PatchValidation(False, "NO_PATCH: Keine Codeänderung gegenüber dem Basis-Commit vorhanden.")

        # Whitespace-Warnungen sind kein Beleg für einen nicht anwendbaren Patch.
        diff_check = _git(repo, ["diff", "--check", base_commit, "--", "."])
        whitespace_warning = (
            " Hinweise: " + (diff_check.stdout + diff_check.stderr).strip()[:500]
            if diff_check.returncode != 0 else ""
        )

        with tempfile.TemporaryDirectory(prefix="mas-patch-index-") as folder:
            # Der Index darf vor `git read-tree` noch NICHT existieren.
            index_path = str(Path(folder) / "index")
            env = dict(os.environ, GIT_INDEX_FILE=index_path)
            read_base = _git(repo, ["read-tree", base_commit], env=env)
            if read_base.returncode != 0:
                return PatchValidation(False, f"Basis-Commit nicht lesbar: {read_base.stderr.strip()[:1500]}")
            check = _git(repo, ["apply", "--cached", "--check", "-"], env=env,
                         input_text=diff.stdout)
            if check.returncode != 0:
                return PatchValidation(False, f"INVALID_PATCH: Git-Patch nicht auf Basis anwendbar: {check.stderr.strip()[:1500]}")

        return PatchValidation(True, "PATCH_APPLICABLE: Git-Patch ist auf dem Basis-Commit anwendbar. Keine Aussage zum Reparaturerfolg." + whitespace_warning)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return PatchValidation(False, f"Patchvalidierung nicht ausführbar: {type(exc).__name__}: {exc}")
