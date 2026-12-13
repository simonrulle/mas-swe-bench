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

"""Isolierte Git-Arbeitskopien für reproduzierbare Benchmark-Läufe."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def run_git(
    repository: Path,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    """Führt einen Git-Befehl im angegebenen Repository aus.

    Der Aufrufer erhält das vollständige ``CompletedProcess``-Objekt mit
    Rückgabecode und Ausgaben zur eigenen Fehlerbehandlung."""
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )


def git_output(repository: Path, *arguments: str) -> str:
    """Führt einen Git-Befehl aus und gibt seine Standardausgabe zurück.

    Abweichende Rückgabecodes werden als Fehler behandelt."""
    result = run_git(repository, *arguments)

    if result.returncode != 0:
        raise RuntimeError(
            f"Git-Befehl fehlgeschlagen: git {' '.join(arguments)}\n"
            f"{result.stderr}"
        )

    return result.stdout.strip()


def get_repository_root(path: Path) -> Path:
    """Liefert das Git-Wurzelverzeichnis zu einem beliebigen Projektpfad."""
    root = git_output(
        path.resolve(),
        "rev-parse",
        "--show-toplevel",
    )
    return Path(root).resolve()


def get_git_directory(path: Path) -> Path:
    """Ermittelt den Git-Pfad für normale und Bare-Repositories."""
    path = path.resolve()

    is_bare = git_output(
        path,
        "rev-parse",
        "--is-bare-repository",
    )

    if is_bare == "true":
        return path

    return get_repository_root(path)


def get_head_commit(repository: Path) -> str:
    """Liest den vollständigen SHA des aktuell ausgecheckten HEAD-Commits."""
    return git_output(repository, "rev-parse", "HEAD")


def get_patch(
    repository: Path,
    base_commit: str,
) -> str:
    """Ermittelt Änderungen gegenüber dem festgelegten Basis-Commit.

    Erfasst Änderungen an versionierten Dateien, nicht neue
    unversionierte Dateien.
    """
    result = run_git(
        repository,
        "diff",
        "--no-ext-diff",
        "--binary",
        base_commit,
        "--",
        ".",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Git-Diff fehlgeschlagen: {result.stderr}")
    return result.stdout


@contextmanager
# Jeder Durchlauf nutzt einen frischen Git-Worktree am gleichen Basis-Commit.
# Dadurch beeinflussen frühere Architekturversuche den Codezustand nicht.
def isolated_worktree(
    source_repository: Path,
    commit: str | None = None,
) -> Iterator[tuple[Path, str]]:
    """Erzeugt einen temporären, isolierten Git-Worktree.

    Die Arbeitskopie wird auch bei Fehlern wieder entfernt.
    """
    source_repository = get_git_directory(source_repository)
    base_commit = commit or get_head_commit(source_repository)

    # Git-Revision vor dem Anlegen auflösen und validieren.
    base_commit = git_output(
        source_repository,
        "rev-parse",
        "--verify",
        f"{base_commit}^{{commit}}",
    )

    temp_root = Path(
        tempfile.mkdtemp(prefix="mas-benchmark-")
    )
    worktree_path = temp_root / "repository"
    created = False

    try:
        result = run_git(
            source_repository,
            "worktree",
            "add",
            "--detach",
            str(worktree_path),
            base_commit,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Git-Worktree konnte nicht angelegt werden:\n"
                + result.stderr
            )

        created = True
        yield worktree_path, base_commit

    finally:
        if created:
            result = run_git(
                source_repository,
                "worktree",
                "remove",
                "--force",
                str(worktree_path),
            )

            if result.returncode != 0:
                print(
                    "[WARNUNG] Worktree konnte nicht automatisch "
                    f"entfernt werden: {result.stderr}"
                )
            else:
                shutil.rmtree(temp_root, ignore_errors=True)
        else:
            shutil.rmtree(temp_root, ignore_errors=True)


    
def get_repository_cache_path(
    repository_name: str,
    cache_root: Path,
) -> Path:
    """Liefert den lokalen Cache-Pfad eines GitHub-Repositories."""
    import re

    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
        repository_name,
    ):
        raise ValueError(
            f"Ungültiger Repository-Name: {repository_name}"
        )

    return cache_root / repository_name.replace("/", "__")


def ensure_repository_cached(
    repository_name: str,
    cache_root: Path,
) -> Path:
    """Klont ein Repository bei Bedarf als Bare-Repository.

    Bestehende Caches werden vor der Nutzung aktualisiert.
    """
    cache_root.mkdir(parents=True, exist_ok=True)

    repository_path = get_repository_cache_path(
        repository_name,
        cache_root,
    )

    if not repository_path.exists():
        url = f"https://github.com/{repository_name}.git"

        print(f"[GIT] Klone Repository: {url}")

        result = subprocess.run(
            [
                "git",
                "clone",
                "--bare",
                url,
                str(repository_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Repository konnte nicht geklont werden:\n"
                + result.stderr
            )
    else:
        print(
            f"[GIT] Verwende Repository-Cache: "
            f"{repository_path}"
        )

        result = run_git(
            repository_path,
            "fetch",
            "--all",
            "--prune",
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Repository-Cache konnte nicht aktualisiert werden:\n"
                + result.stderr
            )

    return repository_path


def verify_base_commit(
    repository_path: Path,
    base_commit: str,
) -> str:
    """Prüft, ob der angegebene Commit lokal verfügbar ist."""
    return git_output(
        repository_path,
        "rev-parse",
        "--verify",
        f"{base_commit}^{{commit}}",
    )
