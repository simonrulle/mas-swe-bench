
"""Prüft die Git-Vorbereitung einer SWE-bench-Lite-Instanz."""

from __future__ import annotations

from pathlib import Path

from benchmark.dataset import get_instance
from benchmark.repository import (
    ensure_repository_cached,
    isolated_worktree,
    verify_base_commit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / "workspace_repos" / "cache"


def main() -> None:
    instance = get_instance(
        "sqlfluff__sqlfluff-1625",
        split="dev",
    )

    print(f"Instanz: {instance.instance_id}")
    print(f"Repository: {instance.repo}")
    print(f"Basis-Commit: {instance.base_commit}")

    repository = ensure_repository_cached(
        instance.repo,
        CACHE_ROOT,
    )

    commit = verify_base_commit(
        repository,
        instance.base_commit,
    )

    print(f"[OK] Commit verfügbar: {commit}")

    with isolated_worktree(
        repository,
        commit=commit,
    ) as (worktree, actual_commit):

        print(f"[OK] Worktree erstellt: {worktree}")

        from benchmark.repository import get_head_commit

        checked_out_commit = get_head_commit(worktree)

        if checked_out_commit != actual_commit:
            raise RuntimeError(
                "Worktree verwendet den falschen Commit."
            )

        print(
            f"[OK] Worktree auf korrektem Commit: "
            f"{checked_out_commit}"
        )

    print("[OK] Temporärer Worktree entfernt.")


if __name__ == "__main__":
    main()
