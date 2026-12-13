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

"""12-Repository-Vorprüfung des internen Reviewer-Testdienstes OHNE LLMs.

Verwendet eine Instanz aus der festgelegten Hauptstudien-Auswahl pro Repository
nur als historisches Docker-Image-/Basis-Commit-Anker. Es werden KEINE Testpatches,
Referenzlösungen oder Problemstellungen der Hauptuntersuchung ausgewertet.

Pro Repository werden zwei invariantenbasierte Smoke-Tests und eine künstliche,
kurzlebige Patch-Reproduktion auf Basis UND Kandidat ausgeführt.
Das Ergebnis ist ein INFRASTRUKTUR-Nachweis, kein Beweis der Reviewerqualität.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from benchmark.repository import (
    ensure_repository_cached,
    get_repository_cache_path,
    isolated_worktree,
    verify_base_commit,
)
from benchmark.test_preflight import DEFAULT_SELECTION, load_selection, repository_from_id
from benchmark.smoke_review_sandbox import smoke_cases
from core.review_test_runner import (
    POLICY_VERSION as REVIEW_TEST_POLICY_VERSION,
    TestCase,
    check_image,
    check_review_environment,
    image_name,
    run_generated_tests,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIRECTORY = ROOT / "results" / "Vorstudie" / "reviewer_repository_preflight"
POLICY_VERSION = "reviewer-repository-preflight-v1"
PACKAGE_IMPORT_ALIASES = {"scikit-learn": "sklearn"}


def select_one_per_repo(selection: list[str]) -> dict[str, str]:
    """Stabile Auswahl nur aus Instanz-IDs; keine Issue-/Testdaten."""
    chosen: dict[str, str] = OrderedDict()
    for instance_id in selection:
        repo = repository_from_id(instance_id)
        chosen.setdefault(repo, instance_id)
    return dict(chosen)


def prefer_existing_image(selection: list[str], chosen: dict[str, str], available: set[str]) -> dict[str, str]:
    """Nutze bereits vorhandene Images der HAUPTAUSWAHL, um Pulls zu sparen."""
    preferred = dict(chosen)
    replaced: set[str] = set()
    for iid in selection:
        repo = repository_from_id(iid)
        if repo not in preferred or repo in replaced:
            continue
        if image_name(iid) in available:
            preferred[repo] = iid
            replaced.add(repo)
    return preferred


def local_image_names() -> set[str]:
    """Liest die lokal verfügbaren Docker-Image-Namen ohne Netzwerkzugriff.

    Bei nicht verfügbarem Docker gibt die Funktion eine leere Menge zurück."""
    try:
        cp = subprocess.run(["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
                            capture_output=True, text=True, timeout=20, check=False)
        return set(cp.stdout.splitlines()) if cp.returncode == 0 else set()
    except (OSError, subprocess.TimeoutExpired):
        return set()


def import_name(repo: str) -> str:
    """Leitet den erwarteten Python-Importnamen aus dem Repository ab.

    Beachtet bekannte Abweichungen zwischen Repository- und Paketnamen."""
    project_name = repo.split("/", 1)[1]
    return PACKAGE_IMPORT_ALIASES.get(project_name, project_name.replace("-", "_"))


def synthetic_patch_case(probe_file: str, expected_text: str) -> TestCase:
    """Reines Patch-Transport-Signal; ausdrücklich KEIN SWE-bench-Reparaturtest."""
    return TestCase(
        name="Synthetischer Git-Patch wird nur im Kandidaten sichtbar",
        category="reproduction",
        requirement=(
            "Künstlicher Preflight: Neue Datei fehlt im Basis-Commit und "
            "ist nach Git-Patch-Anwendung exakt lesbar. Keine Issue-Anforderung."
        ),
        code=(
            "from pathlib import Path\n"
            f"probe = Path('/testbed') / {probe_file!r}\n"
            "assert probe.is_file(), 'Synthetischer Probe-Patch fehlt'\n"
            f"assert probe.read_text(encoding='utf-8') == {expected_text!r}\n"
        ),
    )


def _stage_result(instance_id: str, repo: str) -> dict:
    """Initialisiert den standardisierten Auditdatensatz einer Repository-Vorprüfung."""
    return {
        "preflight_policy_version": POLICY_VERSION,
        "review_test_policy_version": REVIEW_TEST_POLICY_VERSION,
        "instance_id": instance_id,
        "repository": repo,
        "main_issue_used": False,
        "official_test_patch_used": False,
        "patch_type": "synthetic_ephemeral_preflight_only",
        "model_calls": 0,
        "status": "not_run",
        "stage": "init",
        "reason": "",
        "cases": [],
    }


def _cache_repo(repo: str, commit: str) -> Path:
    """Cache nicht unnötig aktualisieren, falls Commit bereits vorhanden."""
    source = get_repository_cache_path(repo, ROOT / "workspace_repos" / "cache")
    if source.is_dir():
        try:
            verify_base_commit(source, commit)
            return source
        except RuntimeError:
            pass
    return ensure_repository_cached(repo, ROOT / "workspace_repos" / "cache")


def run_repository_preflight(
    instance_id: str, repo: str, base_commit: str, *, pull: bool = False
) -> dict:
    """Führt den technischen Preflight für genau ein Repository aus.

    Prüft Docker-Image, Repository-Stand und synthetische Testfälle in einer
    isolierten Umgebung und zeichnet die Ergebnisse je Prüfungsschritt auf.
    Dies ist keine offizielle SWE-bench-Bewertung."""
    report = _stage_result(instance_id, repo)
    report["base_commit"] = base_commit
    report["image"] = image_name(instance_id)
    try:
        report["stage"] = "image"
        image, image_id = check_image(instance_id)
        if not image and pull:
            print(f"    [PULL] {report['image']}", flush=True)
            pulled = subprocess.run(
                ["docker", "pull", report["image"]],
                capture_output=True, text=True, timeout=3600, check=False,
            )
            if pulled.returncode != 0:
                report.update(status="missing_image", reason=(pulled.stderr or pulled.stdout)[-900:])
                return report
            image, image_id = check_image(instance_id)
        if not image:
            report.update(status="missing_image", reason=image_id)
            return report
        report["image_id"] = image_id

        report["stage"] = "git_repository"
        source = _cache_repo(repo, base_commit)
        base = verify_base_commit(source, base_commit)

        with isolated_worktree(source, commit=base) as (worktree, _):
            report["stage"] = "docker_environment"
            ready, explanation = check_review_environment(worktree, image)
            if not ready:
                report.update(status="environment_unavailable", reason=explanation)
                return report

            report["stage"] = "patch_and_tests"
            marker_name = f"mas_preflight_probe_{uuid.uuid4().hex}.py"
            marker_text = "# Temporary MAS patch transport probe. NOT A BENCHMARK FIX.\nVALUE = 42\n"
            (worktree / marker_name).write_text(marker_text, encoding="utf-8")
            tracked = subprocess.run(
                ["git", "add", "-N", "--", marker_name], cwd=worktree,
                capture_output=True, text=True, timeout=15, check=False,
            )
            if tracked.returncode != 0:
                report.update(status="patch_setup_error", reason=tracked.stderr[-900:])
                return report
            cases = smoke_cases(import_name(repo)) + [synthetic_patch_case(marker_name, marker_text)]
            evidence = run_generated_tests(
                worktree, instance_id, cases, prepared_image=image, image_id=image_id
            )
            report["evidence_status"] = evidence.get("status", "unavailable")
            report["evidence_level"] = evidence.get("evidence_level", "not_verified")
            report["cases"] = evidence.get("cases", [])
            report["invalid_cases"] = evidence.get("invalid_cases", [])
            report["reason"] = evidence.get("reason", "")
            if evidence.get("execution_diagnostics"):
                report["execution_diagnostics"] = evidence["execution_diagnostics"]
            if evidence.get("baseline_exit_code") is not None:
                report["baseline_exit_code"] = evidence["baseline_exit_code"]
            if evidence.get("candidate_exit_code") is not None:
                report["candidate_exit_code"] = evidence["candidate_exit_code"]
            if evidence.get("status") == "unavailable":
                report["status"] = "environment_unavailable"
                return report
            report["stage"] = "completed"
            results = {case["name"]: case for case in report["cases"]}
            invariants = cases[:2]
            invariants_ok = all(
                results.get(case.name, {}).get("comparison") == "preserved"
                and results[case.name].get("baseline") == "passed"
                and results[case.name].get("candidate") == "passed"
                for case in invariants
            )
            synthetic = results.get(cases[2].name, {})
            patch_ok = (
                synthetic.get("baseline") == "failed"
                and synthetic.get("candidate") == "passed"
                and synthetic.get("comparison") == "improved"
            )
            report["invariants_ok"] = invariants_ok
            report["synthetic_patch_comparison_ok"] = patch_ok
            report["status"] = "passed" if invariants_ok and patch_ok else "failed"
            if not report["status"] == "passed" and not report["reason"]:
                report["reason"] = "Import, Sandbox oder synthetischer Patch-Vergleich fehlgeschlagen"
        return report
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report.update(status="error", reason=f"{type(exc).__name__}: {exc}"[:1200])
        return report


def _read_cached(path: Path, instance_id: str) -> dict | None:
    """Liest einen vorhandenen Preflight-Bericht nur bei passender Policy ein."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        obj.get("status") == "passed"
        and obj.get("instance_id") == instance_id
        and obj.get("preflight_policy_version") == POLICY_VERSION
        and obj.get("review_test_policy_version") == REVIEW_TEST_POLICY_VERSION
    ):
        return obj
    return None


def _write_json(path: Path, data: dict) -> None:
    """Schreibt einen strukturierten Preflight-Bericht als UTF-8-JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    intermediate = path.with_name(path.name + ".tmp")
    intermediate.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    intermediate.replace(path)


def _print_dev_coverage(chosen: dict[str, str]) -> None:
    """Zeigt die Abdeckung der Validierungsfälle nach Repositories an."""
    from benchmark.dataset import load_instances
    dev = load_instances("dev")
    groups: dict[str, list[str]] = {}
    for item in dev:
        if item.repo in chosen:
            groups.setdefault(item.repo, []).append(item.instance_id)
    print(f"\nEchte Dev-Aufgaben: {len(groups)}/{len(chosen)} Repositories abgedeckt")
    for repo in chosen:
        available = groups.get(repo, [])
        print(f"  {repo:30s} : {', '.join(available) if available else '(kein Dev-Fall)'}")
    print("Hinweis: Für Repositories ohne Dev-Aufgabe kein Issue-Pilot mit der Testauswahl ausführen.")


def main() -> None:
    """Startet die Repository-Vorprüfung anhand der CLI-Parameter.

    Wählt passende Instanzen aus und verwaltet Berichte bzw. lokale Images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION,
                        help="Feste Hauptauswahl (IDs nur für Image-/Commit-Metadaten)")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIRECTORY)
    parser.add_argument("--repo", action="append", default=[],
                        help="Nur bestimmtes Repo, z.B. scikit-learn/scikit-learn; mehrfach möglich")
    parser.add_argument("--pull", action="store_true", help="Fehlende Images ausdrücklich vorab herunterladen")
    parser.add_argument("--prefer-local", action="store_true", help="Pro Repo bereits lokal vorhandene ausgewählte Images bevorzugen")
    parser.add_argument("--rerun", action="store_true", help="Auch früher bestandene Repos erneut prüfen")
    parser.add_argument("--list", action="store_true", help="12 Repositories und Image-Anker auflisten, nichts starten")
    parser.add_argument("--dev-coverage", action="store_true", help="Zusätzlich echte Dev-Aufgaben der 12 Repos anzeigen")
    args = parser.parse_args()

    selected = load_selection(args.selection)
    chosen = select_one_per_repo(selected)
    if args.prefer_local:
        chosen = prefer_existing_image(selected, chosen, local_image_names())
    if args.repo:
        unknown = sorted(set(args.repo) - set(chosen))
        if unknown:
            parser.error("Nicht in Hauptauswahl: " + ", ".join(unknown))
        chosen = {repo: chosen[repo] for repo in args.repo if repo in chosen}

    print(f"Reviewer/Tester-Repository-Preflight: {len(chosen)} Repositories; keine LLM-Aufrufe")
    for repo, instance_id in chosen.items():
        print(f"  {repo:30s} -> {instance_id}")
    if args.dev_coverage:
        _print_dev_coverage(chosen)
    if args.list:
        return

    # Metadaten aus dem Dataset; keine Problemstellungen oder Gold-/Test-Patches.
    from benchmark.dataset import load_instances
    records = {item.instance_id: item for item in load_instances("test")}
    absent = [iid for iid in chosen.values() if iid not in records]
    if absent:
        parser.error("Nicht im Test-Split: " + ", ".join(absent))

    summaries: list[dict] = []
    for number, (repo, iid) in enumerate(chosen.items(), 1):
        print(f"\n[{number}/{len(chosen)}] {repo}: {iid}", flush=True)
        safe_repo = repo.replace("/", "__")
        output = args.report_dir / f"{safe_repo}.json"
        cached = None if args.rerun else _read_cached(output, iid)
        if cached is not None:
            report = cached
            print("  [PASS] Bereits geprüft, übersprungen (--rerun für erneuten Test)")
        else:
            report = run_repository_preflight(
                iid, repo, records[iid].base_commit, pull=args.pull
            )
            _write_json(output, report)
            print(f"  [{report['status'].upper()}] {report.get('reason', '')[:220]}")
        summaries.append({
            "repository": repo, "instance_id": iid,
            "status": report["status"], "stage": report.get("stage", ""),
            "reason": report.get("reason", ""),
            "image_id": report.get("image_id", ""),
            "invariants_ok": report.get("invariants_ok", False),
            "synthetic_patch_comparison_ok": report.get("synthetic_patch_comparison_ok", False),
        })
        _write_json(args.report_dir / "summary.json", {
            "preflight_policy_version": POLICY_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "selected_task_count": len(selected),
            "selected_repository_count": len(chosen),
            "tested_repository_count": len(summaries),
            "passed_repository_count": sum(x["status"] == "passed" for x in summaries),
            "results": summaries,
            "meaning": "Nur Testinfrastruktur und synthetischer Patch; keine LLM-Reviewqualität oder SWE-bench-Reparatur gemessen",
        })

    passed = sum(item["status"] == "passed" for item in summaries)
    print(f"\nErgebnis: {passed}/{len(chosen)} Repositories technisch erfolgreich geprüft")
    print("Protokolle:", args.report_dir.resolve())
    print("Dieser Preflight ersetzt keine echte Dev-Aufgabe mit LLM-Testdesigner und Reviewer.")
    if passed != len(chosen):
        sys.exit(2)


if __name__ == "__main__":
    main()
