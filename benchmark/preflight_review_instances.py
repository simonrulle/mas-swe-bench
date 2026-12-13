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

"""Technischer Reviewer/Tester-Preflight für alle 90 Hauptstudien-Instanzen.

Für JEDE ausgewählte Instanz: geprüftes historisches Docker-Image, genauer
Basis-Commit, zwei invariant-basierte Container-Tests und ein ausschließlich
synthetischer Git-Patch mit Baseline-FAIL / Kandidat-PASS. KEINE LLM-Aufrufe,
KEINE Problemstellungen/Golden-Patches/Benchmark-Tests im Ausführungspfad.

Die erfolgreiche 12-Repo-Stichprobe genügt nicht: Die historischen Images und
Basis-Commits können zwischen Instanzen desselben Repositories abweichen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.preflight_review_repositories import (
    POLICY_VERSION as REPO_PREFLIGHT_POLICY,
    ROOT,
    _write_json,
    run_repository_preflight,
)
from benchmark.repository import get_repository_cache_path, verify_base_commit
from benchmark.test_preflight import DEFAULT_SELECTION, load_selection, repository_from_id
from core.review_test_runner import (
    POLICY_VERSION as REVIEW_TEST_POLICY,
    check_image,
    image_name,
)

POLICY_VERSION = "reviewer-90-instance-preflight-v1"
REPORT_DIRECTORY = ROOT / "results" / "Vorstudie" / "reviewer_instance_preflight"
CACHE_DIRECTORY = ROOT / "workspace_repos" / "cache"
EXPECTED_INSTANCES = 90
EXPECTED_REPOSITORIES = 12

# Bei Codeänderungen am ausführenden Prüfpfad ist ein alter PASS kein
# Integrationsnachweis für den neuen Code mehr. Dokumentation ausgenommen.
CODE_DEPENDENCIES = (
    "benchmark/preflight_review_instances.py",
    "benchmark/preflight_review_repositories.py",
    "benchmark/smoke_review_sandbox.py",
    "benchmark/repository.py",
    "core/review_test_runner.py",
    "core/docker_patch_workspace.py",
)


def implementation_fingerprint(root: Path = ROOT) -> str:
    """Berechnet den Versionsfingerabdruck der testrelevanten Implementierung.

    Bezieht Dateiinhalte und Policy-Versionen ein, damit vorliegende Preflight-
    Ergebnisse nur für denselben technischen Stand wiederverwendet werden."""
    digest = hashlib.sha256()
    for relative in CODE_DEPENDENCIES:
        digest.update(relative.encode("ascii") + b"\0")
        digest.update((root / relative).read_bytes())
        digest.update(b"\0")
    digest.update(REVIEW_TEST_POLICY.encode("ascii"))
    digest.update(REPO_PREFLIGHT_POLICY.encode("ascii"))
    return digest.hexdigest()


def selection_fingerprint(selected: list[str]) -> str:
    """Erzeugt einen stabilen SHA-256-Fingerabdruck der geordneten Instanzauswahl."""
    return hashlib.sha256(("\n".join(selected) + "\n").encode("utf-8")).hexdigest()


def validate_main_selection(selected: list[str]) -> None:
    """Prüft die vorab festgelegte Größe und Repository-Verteilung der Hauptauswahl."""
    if len(selected) != EXPECTED_INSTANCES:
        raise ValueError(
            f"Hauptauswahl enthält {len(selected)} statt {EXPECTED_INSTANCES} Instanzen"
        )
    if len({repository_from_id(iid) for iid in selected}) != EXPECTED_REPOSITORIES:
        raise ValueError("Hauptauswahl muss genau 12 unterschiedliche Repositories enthalten")


def load_public_metadata(selected: list[str]) -> dict[str, tuple[str, str]]:
    """Liest nur instance_id, repo und base_commit, NICHT problem_statement.

    Im Dataset sind auch Gold-/Testfelder vorhanden. Die werden absichtlich
    schon vor der Iteration durch select_columns aus der Ansicht entfernt.
    """
    from datasets import load_dataset
    from benchmark.dataset import COMMIT_PATTERN, DATASET_NAME, REPO_PATTERN

    dataset = load_dataset(DATASET_NAME, split="test")
    if len(dataset) != 300:
        raise ValueError(f"Unerwarteter SWE-bench-Lite-Test-Split: {len(dataset)} statt 300")
    dataset = dataset.select_columns(["instance_id", "repo", "base_commit"])
    wanted = set(selected)
    found: dict[str, tuple[str, str]] = {}
    for record in dataset:
        iid = record["instance_id"]
        if iid not in wanted:
            continue
        repo = record["repo"]
        commit = record["base_commit"]
        if not (isinstance(repo, str) and REPO_PATTERN.fullmatch(repo)
                and repo == repository_from_id(iid)):
            raise ValueError(f"Repository-Mismatch im Test-Split: {iid!r}")
        if not (isinstance(commit, str) and COMMIT_PATTERN.fullmatch(commit)):
            raise ValueError(f"Ungültiger Basis-Commit für {iid!r}")
        if iid in found:
            raise ValueError(f"Doppelte Instanz im Test-Split: {iid}")
        found[iid] = (repo, commit.lower())
    missing = sorted(wanted - found.keys())
    if missing:
        raise ValueError(f"Instanzen fehlen im SWE-bench-Lite-Test-Split: {missing}")
    return found


def report_file(report_dir: Path, instance_id: str) -> Path:
    # Die bestehende selection-Validierung erlaubt keine Pfadtrennzeichen.
    """Leitet einen sicheren instanzspezifischen Pfad für den Preflight-Bericht ab.

    Validiert die Instanz-ID vor der Dateipfadkonstruktion."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-[0-9]+", instance_id):
        raise ValueError("Unsichere Instanz-ID")
    return report_dir / "instances" / (instance_id + ".json")


def _read_matching_report(
    path: Path, instance_id: str, repo: str, base_commit: str,
    fingerprint: str, selection_hash: str,
) -> dict | None:
    """Liest nur einen zur Instanz, Codeversion und Auswahl passenden Altbericht.

    Ungültige, beschädigte oder veraltete Cache-Einträge werden verworfen."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if not (
        data.get("instance_preflight_policy_version") == POLICY_VERSION
        and data.get("implementation_fingerprint") == fingerprint
        and data.get("selection_sha256") == selection_hash
        and data.get("preflight_policy_version") == REPO_PREFLIGHT_POLICY
        and data.get("review_test_policy_version") == REVIEW_TEST_POLICY
        and data.get("instance_id") == instance_id
        and data.get("repository") == repo
        and data.get("base_commit", "").lower() == base_commit.lower()
        and data.get("image") == image_name(instance_id)
        and data.get("main_issue_used") is False
        and data.get("official_test_patch_used") is False
        and data.get("model_calls") == 0
    ):
        return None
    return data


def _cache_is_live(report: dict) -> bool:
    """Nur bei unverändertem lokalen Image und weiterhin vorhandenem Commit PASS.

    Ein Cache-Eintrag ist kein Nachweis mehr, falls Docker das historische Image
    gelöscht oder unter demselben Tag mit einer anderen Image-ID ersetzt hat.
    """
    iid = report["instance_id"]
    image, image_id = check_image(iid)
    if not image or image_id != report.get("image_id"):
        return False
    path = get_repository_cache_path(report["repository"], CACHE_DIRECTORY)
    if not path.is_dir():
        return False
    try:
        actual = verify_base_commit(path, report["base_commit"])
    except (OSError, RuntimeError):
        return False
    return actual.lower() == report["base_commit"].lower()


def _record_statuses(
    selected: list[str], metadata: dict[str, tuple[str, str]],
    report_dir: Path, fingerprint: str, selection_hash: str,
) -> dict[str, dict]:
    """Revalidiert gespeicherte Pässe einmal beim Start, nicht 90-mal je Runde."""
    reports: dict[str, dict] = {}
    for iid in selected:
        repo, commit = metadata[iid]
        file = report_file(report_dir, iid)
        previous = _read_matching_report(file, iid, repo, commit, fingerprint, selection_hash)
        if previous is None:
            reports[iid] = {"instance_id": iid, "repository": repo, "base_commit": commit,
                            "status": "not_run" if not file.exists() else "stale",
                            "reason": "" if not file.exists() else "Veralteter/inkompatibler Bericht"}
        elif previous.get("status") == "passed" and not _cache_is_live(previous):
            reports[iid] = {"instance_id": iid, "repository": repo, "base_commit": commit,
                            "status": "stale", "reason": "Image-ID oder Git-Commit nicht mehr verfügbar"}
        else:
            reports[iid] = previous
    return reports


def _summarize(selected: list[str], reports: dict[str, dict],
               fingerprint: str, selection_hash: str) -> dict[str, Any]:
    """Aggregiert Preflight-Einzelergebnisse nach Status und Repository.

    Ergänzt Fingerabdrücke für die spätere Zuordnung zum Untersuchungsstand."""
    summaries: list[dict] = []
    per_repo: dict[str, Counter] = defaultdict(Counter)
    counts = Counter()
    for iid in selected:
        report = reports[iid]
        repo = repository_from_id(iid)
        status = report.get("status", "not_run")
        counts[status] += 1
        per_repo[repo][status] += 1
        summaries.append({
            "instance_id": iid,
            "repository": repo,
            "base_commit": report.get("base_commit", ""),
            "image": image_name(iid),
            "image_id": report.get("image_id", ""),
            "status": status,
            "stage": report.get("stage", ""),
            "reason": report.get("reason", "")[:1000],
            "invariants_ok": report.get("invariants_ok") is True,
            "synthetic_patch_comparison_ok": report.get("synthetic_patch_comparison_ok") is True,
        })
    passed = counts["passed"]
    return {
        "instance_preflight_policy_version": POLICY_VERSION,
        "implementation_fingerprint": fingerprint,
        "selection_sha256": selection_hash,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_instances": len(selected),
        "expected_repositories": len(per_repo),
        "passed_instances": passed,
        "all_90_ready": len(selected) == EXPECTED_INSTANCES and passed == EXPECTED_INSTANCES,
        "status_counts": dict(sorted(counts.items())),
        "per_repository": {
            repo: {"selected": sum(counter.values()), "passed": counter["passed"],
                   "statuses": dict(sorted(counter.items()))}
            for repo, counter in sorted(per_repo.items())
        },
        "model_calls": 0,
        "main_issues_used": False,
        "official_test_patches_used": False,
        "results": summaries,
        "meaning": (
            "Nur technische Kompatibilität aller einzelnen Docker-Images, Basis-Commits "
            "und eines synthetischen Baseline-/Patch-Vergleichs. Keine Garantie "
            "für LLM-Testqualität, Reproduzierbarkeit realer Issues oder Benchmark-Erfolg."
        ),
    }


def select_requested(selected: list[str], *, repos: list[str],
                     instance_ids: list[str], max_instances: int | None) -> list[str]:
    """Filtert die vorab validierte Auswahl anhand angefragter IDs und Repositories.

    Weist unbekannte Angaben zurück und berücksichtigt eine optionale Obergrenze."""
    available_repos = {repository_from_id(iid) for iid in selected}
    unknown_repos = sorted(set(repos) - available_repos)
    unknown_ids = sorted(set(instance_ids) - set(selected))
    if unknown_repos or unknown_ids:
        raise ValueError(f"Nicht in der Hauptauswahl: Repositories={unknown_repos}, IDs={unknown_ids}")
    if max_instances is not None and max_instances < 1:
        raise ValueError("--max-instances muss mindestens 1 sein")
    result = [iid for iid in selected
              if (not repos or repository_from_id(iid) in repos)
              and (not instance_ids or iid in instance_ids)]
    return result[:max_instances] if max_instances is not None else result


def execute(
    selected: list[str], metadata: dict[str, tuple[str, str]],
    requested: list[str], *, report_dir: Path, fingerprint: str,
    selection_hash: str, pull: bool = False, rerun: bool = False,
) -> tuple[dict, int]:
    """Führt nur requested aus, summary umfasst IMMER die 90er-Hauptauswahl."""
    reports = _record_statuses(selected, metadata, report_dir, fingerprint, selection_hash)
    for n, iid in enumerate(requested, 1):
        repo, commit = metadata[iid]
        print(f"\n[{n}/{len(requested)}] {iid} ({repo})", flush=True)
        cached = reports[iid]
        if not rerun and cached.get("status") == "passed":
            print("  [PASS] Gültiger Image-/Commit-/Adapter-Cache; übersprungen")
        else:
            result = run_repository_preflight(iid, repo, commit, pull=pull)
            result.update({
                "instance_preflight_policy_version": POLICY_VERSION,
                "implementation_fingerprint": fingerprint,
                "selection_sha256": selection_hash,
            })
            reports[iid] = result
            _write_json(report_file(report_dir, iid), result)
            print(f"  [{result['status'].upper()}] {result.get('reason', '')[:230]}", flush=True)
        summary = _summarize(selected, reports, fingerprint, selection_hash)
        _write_json(report_dir / "summary.json", summary)
        print(f"  Fortschritt: {summary['passed_instances']}/{len(selected)} Instanzen", flush=True)

    summary = _summarize(selected, reports, fingerprint, selection_hash)
    _write_json(report_dir / "summary.json", summary)
    failures = sum(reports[iid].get("status") != "passed" for iid in requested)
    return summary, (2 if failures else 0)


def image_audit(requested: list[str], *, report_dir: Path) -> dict:
    """Nur Image-Verfügbarkeit prüfen, kein Git, kein Dataset, keine LLMs."""
    rows = []
    for idx, iid in enumerate(requested, 1):
        image, image_id = check_image(iid)
        print(f"[{idx}/{len(requested)}] {'PRESENT' if image else 'MISSING'} {iid}")
        rows.append({"instance_id": iid, "image": image_name(iid),
                     "present": bool(image), "image_id": image_id if image else ""})
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checked_images": len(rows),
        "present_images": sum(row["present"] for row in rows),
        "images": rows,
        "no_git_or_llm": True,
    }
    _write_json(report_dir / "image_audit.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    """Verarbeitet CLI-Optionen für den Preflight der ausgewählten Instanzen.

    Steuert Ausführung bzw. Image-Audit und schreibt reproduzierbare Berichte."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIRECTORY)
    parser.add_argument("--instance-id", action="append", default=[],
                        help="Nur eine konkrete Hauptstudien-Instanz; mehrfach möglich")
    parser.add_argument("--repo", action="append", default=[],
                        help="Nur Instanzen dieses Repositories; mehrfach möglich")
    parser.add_argument("--max-instances", type=int, default=None,
                        help="Für einen kleinen Anfangslauf nur die ersten N Treffer")
    parser.add_argument("--list", action="store_true",
                        help="90er-Auswahl ohne Hugging Face, Git oder Docker anzeigen")
    parser.add_argument("--images-only", action="store_true",
                        help="Image-Tag/ID für ausgewählte Instanzen ohne Dataset/Git prüfen")
    parser.add_argument("--pull", action="store_true",
                        help="Fehlende historische Images ausdrücklich herunter laden (teils sehr groß)")
    parser.add_argument("--rerun", action="store_true",
                        help="Auch bereits bestandene Instanzen erneut durchlaufen")
    args = parser.parse_args(argv)

    try:
        selected = load_selection(args.selection)
        validate_main_selection(selected)
        requested = select_requested(selected, repos=args.repo,
                                     instance_ids=args.instance_id,
                                     max_instances=args.max_instances)
        if not requested:
            parser.error("Keine passenden Instanzen ausgewählt")
        if args.list:
            print(f"90-Instanzen-Preflight: {len(requested)}/{len(selected)} ausgewählt, keine LLMs")
            for iid in requested:
                print(f"  {iid:44s} {image_name(iid)}")
            return 0
        if args.images_only:
            if args.pull:
                parser.error("--images-only lädt nicht herunter; verwende für fehlende Images --pull ohne --images-only")
            result = image_audit(requested, report_dir=args.report_dir)
            print(f"Images vorhanden: {result['present_images']}/{result['checked_images']}")
            return 0 if result["present_images"] == result["checked_images"] else 2

        # Genau einmal aus dem Test-Split AUSSCHLIESSLICH öffentliche Metadaten.
        metadata = load_public_metadata(selected)
        print(f"Reviewer/Tester-Instanz-Preflight: {len(requested)}/{len(selected)} Instanzen, "
              "12 Repositories, keine LLM-Aufrufe")
        fingerprint = implementation_fingerprint()
        selection_hash = selection_fingerprint(selected)
        summary, code = execute(
            selected, metadata, requested, report_dir=args.report_dir,
            fingerprint=fingerprint, selection_hash=selection_hash,
            pull=args.pull, rerun=args.rerun,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[FEHLER] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"\nGesamt: {summary['passed_instances']}/{len(selected)} Instanzen technisch bestanden")
    print("Alle 90 bereit:", "JA" if summary["all_90_ready"] else "NEIN")
    print("Berichte:", args.report_dir.resolve())
    print("Keine Aussage über das Lösen der Aufgaben oder die Güte LLM-generierter Tests.")
    return code


if __name__ == "__main__":
    sys.exit(main())
