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

"""Kostet keine Modell-Tokens: echten Reviewer-Docker-Sandboxpfad vorab prüfen.

Verwendet ausschließlich selbst definierte harmlose Scratch-/Import-Tests;
keine offiziellen SWE-bench-Testpatches und keine Änderungen am Cache-Repo.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from benchmark.repository import ensure_repository_cached, isolated_worktree, verify_base_commit
from core.review_test_runner import (
    TestCase, check_image, check_review_environment, run_generated_tests,
)

ROOT = Path(__file__).resolve().parents[1]


def smoke_cases(module: str) -> list[TestCase]:
    """Erzeugt synthetische Testfälle zur technischen Prüfung der Docker-Sandbox.

    Die Fälle prüfen Infrastruktur-Eigenschaften und keine SWE-bench-Issue-Lösung."""
    return [
        TestCase(
            name="Scratch-Dateien und Subprozess funktionieren",
            category="invariant",
            requirement="Python-, Dateisystem- und subprocess-Zugriff sind im Docker-Scratch möglich",
            code='''import os, subprocess, sys
from pathlib import Path
folder = Path(os.environ["MAS_REVIEW_SCRATCH"])
# Python 3.6 kann unter ASCII-Locale Unicode-Dateinamen nicht kodieren.
# Unicode-DateiINHALT gezielt mit ASCII-Dateinamen testen.
file = folder / "review-smoke.sql"
file.write_text("SELECT '→';", encoding="utf-8")
assert file.read_text(encoding="utf-8") == "SELECT '→';"
child = subprocess.run([sys.executable, "-c", "print(42)"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
assert child.returncode == 0 and child.stdout.strip() == "42"
''',
        ),
        TestCase(
            name="Repository-Pythonpaket importierbar",
            category="invariant",
            requirement="Das historische Pythonpaket ist in der SWE-bench-Imageumgebung importierbar",
            code=f'''import importlib
module = importlib.import_module({module!r})
assert module is not None
''',
        ),
    ]


def main() -> None:
    """Startet den technischen Smoke-Test für ein gewähltes Repository-Image.

    Bereitet die Testumgebung vor und protokolliert die Durchführbarkeit der
    synthetischen Tests ohne zusätzliche LLM-Aufrufe."""
    parser = argparse.ArgumentParser(
        description="Docker-Reproduktionsumgebung ohne LLM-Aufrufe testen"
    )
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()

    from benchmark.dataset import get_instance
    instance = get_instance(args.instance_id, args.split)
    image, image_id = check_image(instance.instance_id)
    if not image:
        raise SystemExit("Image fehlt: " + image_id)
    source = ensure_repository_cached(instance.repo, ROOT / "workspace_repos" / "cache")
    commit = verify_base_commit(source, instance.base_commit)
    with isolated_worktree(source, commit=commit) as (worktree, _):
        ready, explanation = check_review_environment(worktree, image)
        if not ready:
            raise SystemExit("Vorprüfung fehlgeschlagen: " + explanation)
        module = instance.repo.split("/", 1)[-1].replace("-", "_")
        evidence = run_generated_tests(
            worktree, instance.instance_id, smoke_cases(module),
            prepared_image=image, image_id=image_id,
        )
    print(json.dumps({
        "instance_id": instance.instance_id,
        "docker_test_status": evidence.get("status"),
        "evidence_level": evidence.get("evidence_level"),
        "cases": evidence.get("cases", []),
        "reason": evidence.get("reason", ""),
    }, ensure_ascii=False, indent=2))
    cases = evidence.get("cases", [])
    if not (len(cases) == 2 and all(
            item["baseline"] == "passed" and item["candidate"] == "passed"
            for item in cases)):
        raise SystemExit("Mindestens eine Baseline-/Patch-Docker-Prüfung fehlgeschlagen")
    print("[OK] Zwei gleiche, isolierte Testausführungen auf Baseline und Patch.")


if __name__ == "__main__":
    main()
