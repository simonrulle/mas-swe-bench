"""Validiert reguläre Repository-Tests OHNE LLM und OHNE SWE-bench-Harness-Evaluation.

Beispiel:
  .venv-wsl/bin/python -m benchmark.validate_internal_tests \
      --instance-id marshmallow-code__marshmallow-1359
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.dataset import get_instance
from benchmark.repository import ensure_repository_cached, isolated_worktree, verify_base_commit
from core.docker_test_runner import ensure_docker_test_environment, run_docker_tests

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "workspace_repos" / "cache"


def _get_instance(instance_id: str, split: str):
    if split != "auto":
        return get_instance(instance_id, split), split
    try:
        return get_instance(instance_id, "dev"), "dev"
    except ValueError as exc:
        if "Instanz nicht gefunden:" not in str(exc):
            raise
    return get_instance(instance_id, "test"), "test"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--split", choices=("auto", "dev", "test"), default="auto")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout muss positiv sein")

    instance, split = _get_instance(args.instance_id, args.split)
    print(f"[VORPRÜFUNG] {instance.instance_id} ({instance.repo}) / Split: {split}", flush=True)
    print(f"[VORPRÜFUNG] Basis-Commit: {instance.base_commit}", flush=True)
    repository = ensure_repository_cached(instance.repo, CACHE_ROOT)
    commit = verify_base_commit(repository, instance.base_commit)
    image = ensure_docker_test_environment(instance.instance_id)
    print(f"[VORPRÜFUNG] Docker: {image['image']}", flush=True)
    print(f"[VORPRÜFUNG] Image-ID: {image['image_id']}", flush=True)
    print(f"[VORPRÜFUNG] Ausgewählte reguläre Tests: {image['tests']}", flush=True)
    with isolated_worktree(repository, commit=commit) as (worktree, _):
        outcome = run_docker_tests(worktree, instance.instance_id, timeout=args.timeout)
    print("\n=== TESTERGEBNIS AUF UNVERÄNDERTEM BASIS-COMMIT ===")
    print(f"Status: {outcome.status}")
    print(f"Exit-Code: {outcome.exit_code}")
    print(outcome.output[-15000:])
    print("\nEs wurden weder offizielle Bewertungstests noch LLM-Agenten ausgeführt.")
    if outcome.status == "infrastructure_error":
        raise SystemExit(2)
    if outcome.status == "failed":
        print("ACHTUNG: Reguläre Tests schlagen bereits am Basis-Commit fehl. "
              "Ursache prüfen, bevor diese Konfiguration für die Evaluation verwendet wird.")
        raise SystemExit(3)
    if outcome.status != "passed":
        raise SystemExit(4)
    print("[VORPRÜFUNG] Reguläre Tests auf Basis-Commit bestanden.")


if __name__ == "__main__":
    main()
