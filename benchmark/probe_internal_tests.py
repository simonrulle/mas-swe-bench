"""Infrastruktur-Vorprüfung für SWE-bench-Lite-Instanzen ohne LLM-Aufrufe.

Aufrufe:
  python -m benchmark.probe_internal_tests --overview
  python -m benchmark.probe_internal_tests --instance-id psf__requests-2317
  python -m benchmark.probe_internal_tests --instance-id psf__requests-2317 --tests tests --run

--overview: ausschließlich lokale Informationen, kein Download.
--instance-id: Git-Repository für unveränderten base_commit vorbereiten und
               verfügbare Testpfade anzeigen (kein Docker, keine Tests).
--run:         manuell gewählten Testpfad gegen unveränderten base_commit im
               bestehenden isolierten Docker-Testsystem ausführen.

Bewertungsdaten (test_patch, patch, FAIL_TO_PASS, PASS_TO_PASS) werden nie gelesen.
Automatisch gefundene Testpfade sind Vorschläge, keine validierten Testprofile.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from benchmark.test_preflight import load_selection, repository_from_id
from core.docker_test_runner import get_test_config

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "workspace_repos" / "cache"
LOG_ROOT = ROOT / "logs" / "infrastructure_checks"
TEST_PATH_RE = re.compile(r"^[A-Za-z0-9_.\-/]+(?:::[A-Za-z0-9_]+)*$")


def instance_image(instance_id: str) -> str:
    """Dokumentiertes Namensschema der vorhandenen SWE-bench-Docker-Images."""
    if not re.fullmatch(r"[\w.-]+__[\w.-]+-\d+", instance_id):
        raise ValueError(f"Ungültige Instanz-ID: {instance_id!r}")
    return "swebench/sweb.eval.x86_64." + instance_id.replace("__", "_1776_").lower() + ":latest"


def test_path_only(raw: str, repository: Path) -> str:
    """Nur existierende lokale pytest-Pfade, keine Kommandos oder Traversals."""
    value = raw.strip()
    if value != raw or not TEST_PATH_RE.fullmatch(value) or value.startswith("-"):
        raise ValueError("--tests erwartet genau einen relativen pytest-Datei-/Verzeichnispfad (optional ::Testname).")
    relative = value.split("::", 1)[0]
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("--tests darf nicht außerhalb des Repositories liegen.")
    candidate = (repository / path).resolve()
    if not candidate.is_relative_to(repository.resolve()) or not candidate.exists():
        raise ValueError(f"Testziel existiert auf diesem Basis-Commit nicht: {relative}")
    if not (candidate.is_dir() or candidate.suffix == ".py"):
        raise ValueError("Testziel muss ein Verzeichnis oder eine Python-Testdatei sein.")
    return value


def overview(selected: list[str]) -> None:
    groups: dict[str, list[str]] = defaultdict(list)
    for instance in selected:
        groups[repository_from_id(instance)].append(instance)
    print(f"Auswahl: {len(selected)} Aufgaben aus {len(groups)} Repositories")
    print("Repository | Anzahl | Erstes Beispiel | Testprofil | Git-Cache")
    for repo, instances in sorted(groups.items()):
        example = instances[0]
        profile_count = sum(get_test_config(i) is not None for i in instances)
        cached = (CACHE_ROOT / repo.replace("/", "__")).is_dir()
        print(f"{repo} | {len(instances)} | {example} | {profile_count}/{len(instances)} | {'ja' if cached else 'nein'}")
    print("Hinweis: Ein gefundenes Testprofil ist noch nicht als funktionierend validiert.")
    print("Die Übersicht lädt keine Repositories, Images oder SWE-bench-Bewertungsdaten.")


def show_repo_tests(repository: Path) -> None:
    print("\nMögliche vorhandene Testverzeichnisse auf dem Basis-Commit:")
    found = False
    for candidate in ("tests", "test", "testing", "test_suite", "sympy", "sklearn", "django", "src"):
        node = repository / candidate
        if node.is_dir():
            # Namenshinweise, keine automatische pauschale Eignungsfreigabe
            print("  -", candidate + "/")
            found = True
    if not found:
        print("  Keine typischen Verzeichnisse im Repository-Wurzelverzeichnis gefunden")
    files = sorted(repository.glob("tests/test_*.py"))[:8]
    files += sorted(repository.glob("test/test_*.py"))[:8]
    if files:
        print("Beispiele für vorhandene Testdateien:")
        for file in files[:12]:
            print("  -", file.relative_to(repository))
    print("Test-Konfigurationsdateien:")
    present = [p for p in ("pytest.ini", "tox.ini", "pyproject.toml", "setup.cfg", "runtests.py", "tests/runtests.py") if (repository / p).exists()]
    print("  ", ", ".join(present) if present else "Keine der geprüften Dateien gefunden")
    print("Diese Hinweise ersetzen keinen Probelauf. Manche Repositories benötigen spezielle Testbefehle.")


def write_report(report: dict[str, Any]) -> Path:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = report["instance_id"].replace("/", "_")
    import uuid
    path = LOG_ROOT / f"{stem}__{timestamp}_{uuid.uuid4().hex[:6]}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def probe(instance_id: str, *, run: bool, tests: str | None, timeout: int, httpbin: bool = False, baseline: bool = False) -> int:
    # Bibliothek lädt ausschließlich die für den Agenten erlaubten Metadatenfelder.
    from benchmark.dataset import get_instance
    from benchmark.repository import ensure_repository_cached, verify_base_commit, isolated_worktree

    instance = get_instance(instance_id, "test")
    print(f"[INFRA] Instanz: {instance.instance_id} / Repository: {instance.repo}", flush=True)
    print(f"[INFRA] Basis-Commit: {instance.base_commit}", flush=True)
    repository = ensure_repository_cached(instance.repo, CACHE_ROOT)
    commit = verify_base_commit(repository, instance.base_commit)
    with isolated_worktree(repository, commit=commit) as (worktree, _):
        show_repo_tests(worktree)
        if not run:
            print("\n[INFRA] Nur Inspektion. Kein Docker-Test, kein LLM-Aufruf.")
            print(f"Voraussichtliches Image: {instance_image(instance_id)}")
            return 0
        assert tests is not None
        target = test_path_only(tests, worktree)
        # Temporäre Zuordnung NUR in diesem Prüfprozess, nicht im Agenten-Runner.
        # Dadurch kann ein Testziel erprobt werden, bevor es freigegeben wird.
        from core.docker_test_runner import TEST_CONFIGS, ensure_docker_test_environment, run_docker_tests
        previous = TEST_CONFIGS.get(instance_id)
        TEST_CONFIGS[instance_id] = {
            "image": instance_image(instance_id), "tests": target,
            **({"service": "httpbin"} if httpbin else {}),
        }
        started = time.perf_counter()
        try:
            config = ensure_docker_test_environment(instance_id)
            print(f"[INFRA] Docker-Image-ID: {config['image_id']}", flush=True)
            print(f"[INFRA] Testziel: {target}", flush=True)
            if baseline:
                from core.baseline_tests import prepare_baseline
                baseline_path, baseline_data = prepare_baseline(
                    worktree, instance_id, commit, config, timeout=timeout,
                )
                print("[INFRA] Baseline:", baseline_path, flush=True)
                # Zweite Ausführung auf dem exakt gleichen unveränderten Commit:
                # Hier sollte nichts als neue Regression gemeldet werden.
                outcome = run_docker_tests(
                    worktree, instance_id, timeout=timeout,
                    baseline_record=baseline_data,
                )
            else:
                outcome = run_docker_tests(worktree, instance_id, timeout=timeout)
        finally:
            if previous is None:
                TEST_CONFIGS.pop(instance_id, None)
            else:
                TEST_CONFIGS[instance_id] = previous
        elapsed = round(time.perf_counter() - started, 3)
        report = {
            "purpose": "internal_repository_baseline_test_only",
            "instance_id": instance_id,
            "split": "test",
            "repository": instance.repo,
            "base_commit": commit,
            "test_target": target,
            "internal_test_service": "httpbin" if httpbin else None,
            "network_isolation": "docker_internal_bridge" if httpbin else "none",
            "image": config["image"],
            "image_id": config["image_id"],
            "test_status": outcome.status,
            "raw_test_status": outcome.raw_status,
            "baseline_comparison": outcome.comparison,
            "exit_code": outcome.exit_code,
            "duration_seconds": elapsed,
            "output_tail": outcome.output[-10000:],
            "official_evaluation_used": False,
            "llm_used": False,
        }
        path = write_report(report)
        print("\n=== BASIS-COMMIT-TEST (OHNE PATCH) ===")
        print("Status:", outcome.status, "| Exit-Code:", outcome.exit_code)
        print(outcome.output[-3000:])
        print("Infrastrukturbericht:", path)
        if outcome.status == "passed":
            if baseline:
                print("[OK] Bei identischem Basis-Commit wurden keine neuen Regressionen erkannt.")
                if outcome.raw_status == "failed":
                    print("[HINWEIS] Der rohe Testlauf hat bestehende Fehler; dies ist KEIN grüner Testlauf.")
            else:
                print("[OK] Gewähltes Testziel besteht auf diesem Basis-Commit.")
            print("[HINWEIS] Testprofil ist noch NICHT in der Benchmark-Konfiguration freigegeben.")
            return 0
        print("[ACHTUNG] Dieses Testziel kann noch nicht für die Hauptuntersuchung freigegeben werden.")
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--overview", action="store_true", help="Nur lokale Konfiguration anzeigen")
    mode.add_argument("--instance-id", help="Eine ausgewählte Aufgabe zur Infrastrukturprüfung")
    parser.add_argument("--run", action="store_true", help="Testziel im Docker-Image gegen Basis-Commit ausführen")
    parser.add_argument("--httpbin", action="store_true", help="Isolierten HTTPBin-Sidecar fuer diesen Probelauf automatisch starten")
    parser.add_argument("--baseline", action="store_true", help="Test-Baseline erfassen und ohne Codeänderung gegen sich selbst vergleichen")
    parser.add_argument("--tests", help="Ein EXISTIERENDER regulärer Repository-Testpfad; nur mit --run")
    parser.add_argument("--timeout", type=int, default=300, help="Zeitlimit nur für diesen infrastrukturellen Probelauf")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout muss positiv sein")
    if args.overview and (args.run or args.tests or args.httpbin or args.baseline):
        parser.error("--overview lässt sich nicht mit --run/--tests kombinieren")
    if (args.httpbin or args.baseline) and not args.run:
        parser.error("--httpbin ist nur zusammen mit --run und --tests erlaubt")
    if args.run != (args.tests is not None):
        parser.error("--run und --tests müssen zusammen angegeben werden")
    selected = load_selection()
    if args.overview:
        overview(selected)
        return
    if args.instance_id not in selected:
        parser.error("Instanz-ID gehört nicht zu den 90 ausgewählten Aufgaben")
    try:
        code = probe(args.instance_id, run=args.run, tests=args.tests, timeout=args.timeout, httpbin=args.httpbin, baseline=args.baseline)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"[INFRA-FEHLER] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(3) from None
    raise SystemExit(code)


if __name__ == "__main__":
    main()
