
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
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )


def git_output(repository: Path, *arguments: str) -> str:
    result = run_git(repository, *arguments)

    if result.returncode != 0:
        raise RuntimeError(
            f"Git-Befehl fehlgeschlagen: git {' '.join(arguments)}\n"
            f"{result.stderr}"
        )

    return result.stdout.strip()


def get_repository_root(path: Path) -> Path:
    root = git_output(
        path.resolve(),
        "rev-parse",
        "--show-toplevel",
    )
    return Path(root).resolve()


def get_head_commit(repository: Path) -> str:
    return git_output(repository, "rev-parse", "HEAD")


def get_patch(
    repository: Path,
    base_commit: str,
) -> str:
    """Ermittelt Änderungen gegenüber dem festgelegten Basis-Commit.

    Erfasst Änderungen an versionierten Dateien, nicht neue
    unversionierte Dateien.
    """
    return git_output(
        repository,
        "diff",
        "--no-ext-diff",
        "--binary",
        base_commit,
        "--",
        ".",
    )


@contextmanager
def isolated_worktree(
    source_repository: Path,
    commit: str | None = None,
) -> Iterator[tuple[Path, str]]:
    """Erzeugt einen temporären, isolierten Git-Worktree.

    Die Arbeitskopie wird auch bei Fehlern wieder entfernt.
    """
    source_repository = get_repository_root(source_repository)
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
