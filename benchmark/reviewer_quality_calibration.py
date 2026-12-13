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

"""Isolierte LLM-Reviewer-Qualitätsprüfung: 12 synthetische Fälle × 2 Patches.

KEINE Aufgabenlösung aus SWE-bench Lite. Aus dem Hauptsplit werden weder
Problemstellungen noch offizielle Bewertungs- oder Referenzpatches gelesen.
Die 12 vorher positiv getesteten Instanzen liefern lediglich Git-Basis-Commit
und historisches Docker-Image. Alle Änderungen erfolgen in temporären Worktrees.

Ein einziger LLM-Testplan pro Repo bewertet beide Varianten; die echten
v13-Reviewer-Nodes bearbeiten die korrekte und die defekte Variante unabhängig.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark.preflight_review_repositories import (
    REPORT_DIRECTORY as PREFLIGHT_DIRECTORY,
    _cache_repo,
    select_one_per_repo,
)
from benchmark.repository import isolated_worktree, verify_base_commit
from benchmark.reviewer_quality_cases import (
    CASES, CASE_BY_REPO, QualityCase, analysis_for, issue_for, verify_oracle,
)
from benchmark.test_preflight import DEFAULT_SELECTION, load_selection
from core.review_test_runner import (
    TestCase, check_image, check_review_environment, image_name, run_generated_tests,
)

ROOT = Path(__file__).resolve().parents[1]
# Preserve BOTH historical calibrations: v14 (18/24) and v15 (22/24).
# Their nominal accuracy used reference candidates subsequently shown to be
# incomplete. This v16 result is development retesting, not a holdout metric.
DEFAULT_REPORT_DIR = ROOT / "results" / "Vorstudie" / "reviewer_quality_calibration_v3"
POLICY_VERSION = "synthetic-reviewer-quality-paired-v3-expanded-oracles"


def digest(text: str) -> str:
    """Erstellt einen SHA-256-Fingerabdruck über die übergebenen Binärdaten."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def implementation_fingerprint() -> str:
    """Gegen unbemerkte Wiederverwendung nach Reviewer-/Testeränderungen."""
    names = ("core/reviewer.py", "core/review_test_planner.py",
             "core/review_test_runner.py", "core/test_plan_cache.py",
             "core/review_context.py", "core/analysis_handoff.py",
             "core/docker_patch_workspace.py", "core/patch_validation.py",
             "benchmark/reviewer_quality_cases.py",
             "benchmark/reviewer_quality_oracles.py",
             "benchmark/reviewer_quality_calibration.py")
    hasher = hashlib.sha256()
    for name in names:
        hasher.update(name.encode("ascii"))
        hasher.update((ROOT / name).read_bytes())
    return hasher.hexdigest()


def load_preflight_anchor(repo: str, directory: Path, selection: set[str]) -> dict:
    """Nur die lokal schon geprüften Image-/Commit-Metadaten, KEINE Issue-Daten."""
    path = directory / (repo.replace("/", "__") + ".json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Preflight-Bericht fehlt/ungültig für " + repo + ": " + str(exc)) from exc
    if not isinstance(data, dict) or data.get("repository") != repo or data.get("status") != "passed":
        raise ValueError("Repository wurde nicht erfolgreich technisch geprüft: " + repo)
    iid = data.get("instance_id")
    commit = data.get("base_commit")
    if (not isinstance(iid, str) or iid not in selection
            or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit)
            or data.get("image") != image_name(iid)):
        raise ValueError("Preflight-Anker nicht zur festen Hauptauswahl passend: " + repo)
    return {"instance_id": iid, "base_commit": commit, "image_id": data.get("image_id", "")}


def select_package_source(repo_path: Path, task: QualityCase) -> tuple[str, str]:
    """Nur schon versionierte Produktionsdatei; Test- und Benchmarkpfade tabu."""
    listing = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        cwd=repo_path, capture_output=True, text=True, timeout=25, check=True,
    ).stdout.splitlines()
    for module in task.import_candidates:
        target = module.replace(".", "/") + "/__init__.py"
        candidates = [p for p in listing if p == target or p.endswith("/" + target)]
        candidates = [p for p in candidates if not any(
            part in ("test", "tests", "testing", "benchmark", "benchmarks", "docs", "examples") or part.startswith("test_")
            for part in Path(p).parts
        )]
        if candidates:
            # Präferiere Repo-Wurzel, dann src/ und lib/; keine Tests.
            candidates.sort(key=lambda p: (
                0 if p == target else 1 if p == "src/" + target else 2 if p == "lib/" + target else 3,
                len(Path(p).parts), p,
            ))
            chosen = candidates[0]
            resolved = (repo_path / chosen).resolve()
            if not resolved.is_relative_to(repo_path.resolve()) or not resolved.is_file():
                raise ValueError("Quelldatei nicht im temporären Worktree: " + chosen)
            return module, chosen
    raise ValueError("Kein sicheres bestehendes Paket-__init__.py gefunden: " + task.repo)


def original_code_excerpt(repo_path: Path, relative_path: str, limit: int = 3000) -> str:
    """Liest nur den unveränderten Originalcode, bevor Kandidaten existieren."""
    cp = subprocess.run(["git", "show", "HEAD:" + relative_path], cwd=repo_path,
                        capture_output=True, timeout=30, check=True)
    original = cp.stdout.decode("utf-8", errors="replace")
    return ("UNMODIFIED BASELINE SOURCE " + relative_path + " (tail only):\n" + original[-limit:])[:limit + 120]


def create_variant(worktree: Path, relative_path: str, source: str) -> str:
    """Verändert NUR die bestehende Datei im automatisch entfernten Worktree."""
    target = (worktree / relative_path).resolve()
    if not target.is_relative_to(worktree.resolve()) or not target.is_file() or target.is_symlink():
        raise ValueError("Ungültiges temporäres Patchziel: " + relative_path)
    original = target.read_bytes()
    if b"\x00" in original:
        raise ValueError("Nichttextuelle Python-Paketdatei")
    addition = ("\n\n# SYNTHETIC MAS REVIEW CALIBRATION (NOT A BENCHMARK FIX)\n" +
                source.rstrip() + "\n").encode("utf-8")
    target.write_bytes(original + addition)
    cp = subprocess.run(["git", "diff", "--no-ext-diff", "HEAD", "--", relative_path],
                        cwd=worktree, capture_output=True, timeout=30, check=True)
    patch = cp.stdout.decode("utf-8", errors="replace")
    if not patch.startswith("diff --git "):
        raise RuntimeError("Synthetischer Kandidatenpatch fehlt")
    return patch


def check_synthetic_import(worktree: Path, instance_id: str, module: str, function: str,
                           image: str, image_id: str) -> dict:
    """Kleine Zwei-Container-Prüfung VOR teuren LLM-Aufrufen.

    Das Fehlerbild muss ausschließlich auf der temporär ergänzten Funktion
    beruhen. Ein synthetisches Paket, das aus dem Image statt dem Worktree
    geladen wird, ist KEINE gültige Reviewer-Kalibrierungsgrundlage.
    """
    case = TestCase(
        name="Synthetic helper visible in patched Python package",
        category="reproduction",
        requirement="Paketimport enthält die temporär ergänzte Funktion nur im Kandidaten",
        code=("import " + module + "\n"
              "assert hasattr(" + module + ", '" + function + "'), 'synthetic helper absent'\n"),
    )
    evidence = run_generated_tests(
        worktree, instance_id, [case], prepared_image=image, image_id=image_id,
    )
    results = evidence.get("cases", [])
    valid = (len(results) == 1 and results[0].get("comparison") == "improved"
             and results[0].get("baseline") == "failed"
             and results[0].get("candidate") == "passed")
    return {"passed": valid, "status": evidence.get("status"),
            "cases": results, "reason": evidence.get("reason", ""),
            "execution_diagnostics": evidence.get("execution_diagnostics", {})}


def summarize_review(update: dict, expected: str, patch: str) -> dict:
    """Extrahiert die wesentlichen Reviewer-Befunde für den Kalibrierbericht."""
    status = update.get("review_status", "not_run")
    evidence = update.get("review_test_evidence") or {}
    cases = evidence.get("cases", [])
    is_real_review = status in ("accepted", "needs_revision") and bool(update.get("patch_applicable"))
    return {
        "expected_verdict": expected,
        "review_status": status,
        "verdict_correct": (status == expected) if is_real_review else None,
        "patch_applicable": bool(update.get("patch_applicable")),
        "patch_sha256": digest(patch),
        "review_feedback": update.get("review_feedback", "")[:4000],
        "review_checks": update.get("review_checks", {}),
        "test_status": update.get("test_status", "not_run"),
        "test_evidence": evidence,
        "test_plan_cache_status": update.get("review_checks", {}).get("test_plan_cache_status"),
        "test_comparisons": [{k: c.get(k) for k in (
            "name", "category", "baseline", "candidate", "comparison", "baseline_error", "candidate_error"
        )} for c in cases],
    }


def discrimination(good: dict, bad: dict) -> dict:
    """Testkraft: derselbe generierte Reproduktionsfall muss Kandidaten trennen."""
    g = {c["name"]: c for c in good.get("test_comparisons", []) if c.get("category") == "reproduction"}
    b = {c["name"]: c for c in bad.get("test_comparisons", []) if c.get("category") == "reproduction"}
    distinguishing = [name for name in g.keys() & b.keys()
                      if g[name].get("baseline") == "failed"
                      and b[name].get("baseline") == "failed"
                      and g[name].get("candidate") == "passed"
                      and b[name].get("candidate") == "failed"]
    return {"discriminates": bool(distinguishing),
            "discriminating_test_names": sorted(distinguishing),
            "reproduction_test_names": sorted(g.keys() & b.keys()),
            "limitations": "Synthetische Aufgaben; keine Schätzung der SWE-bench-Fehlererkennungsrate"}


def evaluate_repository(repo: str, anchor: dict, *, max_total_tokens: int = 100000,
                        smoke_only: bool = False) -> dict:
    """Eine Designrunde + ZWEI unabhängige Produktions-Reviewer-Knoten."""
    # Teure Abhängigkeiten absichtlich erst beim echten LLM-Lauf laden.
    task = CASE_BY_REPO[repo]
    verify_oracle(task)
    iid = anchor["instance_id"]
    result = {"policy_version": POLICY_VERSION, "repository": repo,
              "instance_id": iid, "base_commit": anchor["base_commit"],
              "main_issue_used": False, "official_test_patch_used": False,
              "candidate_type": "synthetic_known_good_vs_deliberately_faulty",
              "implementation_sha256": implementation_fingerprint(),
              "expected_assessments": 2, "status": "not_started",
              "max_total_tokens": max_total_tokens,
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    image, current_id = check_image(iid)
    if not image:
        result.update(status="missing_image", reason=current_id)
        return result
    if anchor["image_id"] and anchor["image_id"] != current_id:
        result.update(status="image_changed", reason="Image-Digest unterscheidet sich vom geprüften Preflight")
        return result
    result["image_id"] = current_id
    source = _cache_repo(repo, anchor["base_commit"])
    base_commit = verify_base_commit(source, anchor["base_commit"])
    with isolated_worktree(source, commit=base_commit) as (base_worktree, _):
        compatible, reason = check_review_environment(base_worktree, image)
        if not compatible:
            result.update(status="environment_unavailable", reason=reason)
            return result
        module, relative = select_package_source(base_worktree, task)
        issue = issue_for(task, module)
        analysis = analysis_for(task, module)
        original_code = original_code_excerpt(base_worktree, relative)
    result["fixture"] = {
        "module": module, "target": relative, "function": task.function,
        "issue_sha256": digest(issue), "specification": task.specification,
        "known_good_code_sha256": digest(task.good_source),
        "known_faulty_code_sha256": digest(task.bad_source),
        "oracle_validated": True,
    }
    # Der Evaluationsfall verändert ausschließlich temporäre Worktrees.
    with isolated_worktree(source, commit=base_commit) as (smoke_worktree, _):
        create_variant(smoke_worktree, relative, task.good_source)
        result["synthetic_import_smoke"] = check_synthetic_import(
            smoke_worktree, iid, module, task.function, image, current_id,
        )
    if not result["synthetic_import_smoke"]["passed"]:
        result.update(status="synthetic_import_unavailable",
                      reason="Funktion aus temporärem Paketpatch im Docker-Image nicht sichtbar")
        return result
    if smoke_only:
        result["status"] = "smoke_passed"
        return result

    # Projekt-LangGraph/LLM erst NACH abgeschlossenem synthetischem Docker-Check.
    from benchmark.metrics import collect_metrics, TokenLimitExceeded
    from core.review_test_planner import design_tests, TEST_DESIGN_PROMPT
    from core.reviewer import reviewer_node, REVIEWER_PROMPT
    from core.test_plan_cache import serialize_plan
    result["test_designer_prompt_sha256"] = digest(TEST_DESIGN_PROMPT)
    result["reviewer_prompt_sha256"] = digest(REVIEWER_PROMPT)
    result["status"] = "planning"

    with collect_metrics(max_total_tokens=max_total_tokens) as collector:
        try:
            plan = design_tests(issue, analysis, original_code)
            stored = serialize_plan(plan, issue, analysis)
            result["test_plan"] = {
                "status": plan.get("status"), "reason": plan.get("reason", ""),
                "rationale": plan.get("rationale", ""),
                "invalid_cases": plan.get("invalid_cases", []),
                "cases": [{"name": c.name, "category": c.category,
                            "requirement": c.requirement,
                            "sha256": digest(c.code), "code": c.code}
                           for c in plan.get("cases", [])],
            }
            if plan.get("status") != "planned":
                result.update(status="invalid_test_plan",
                              reason=plan.get("reason", "LLM hat keine gültige Testsuite erzeugt"))
            else:
                result["status"] = "reviewing"
            for kind in (() if plan.get("status") != "planned" else ("known_good", "known_faulty")):
                impl = task.good_source if kind == "known_good" else task.bad_source
                expected = "accepted" if kind == "known_good" else "needs_revision"
                with isolated_worktree(source, commit=base_commit) as (worktree, _):
                    patch = create_variant(worktree, relative, impl)
                    state = {
                        "issue_description": issue,
                        "analysis_summary": analysis,
                        "repo_path": str(worktree),
                        "instance_id": iid,
                        "iteration_count": 1,
                        "current_patch": patch,
                        "stagnant_patch_count": 0,
                        "review_test_plan": stored,
                    }
                    update = reviewer_node(state)
                    result[kind] = summarize_review(update, expected, patch)
            if plan.get("status") == "planned":
                result["discrimination"] = discrimination(result["known_good"], result["known_faulty"])
                decisions = [result[k].get("verdict_correct") for k in ("known_good", "known_faulty")]
                result["correct_review_decisions"] = sum(value is True for value in decisions)
                result["assessments_completed"] = sum(value is not None for value in decisions)
                reused = all(result[k].get("test_plan_cache_status") == "reused"
                             for k in ("known_good", "known_faulty"))
                result["same_test_plan_reused"] = reused
                result["status"] = (
                    "completed" if all(value is not None for value in decisions) and reused
                    else "incomplete"
                )
        except TokenLimitExceeded as exc:
            result.update(status="token_limit_reached", reason=str(exc))
        except Exception as exc:
            result.update(status="error", reason="{}: {}".format(type(exc).__name__, str(exc)[:1200]))
        finally:
            result["metrics"] = collector.snapshot()
            result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def result_is_current(report: dict, repo: str, anchor: dict) -> bool:
    """Prüft, ob ein gespeichertes Kalibrierergebnis zum aktuellen Code- und Policy-Stand gehört."""
    return (report.get("policy_version") == POLICY_VERSION
            and report.get("repository") == repo
            and report.get("instance_id") == anchor["instance_id"]
            and report.get("base_commit") == anchor["base_commit"]
            and report.get("image_id") == anchor["image_id"]
            and report.get("implementation_sha256") == implementation_fingerprint()
            and report.get("status") == "completed"
            and "known_good" in report and "known_faulty" in report)


def summarize_smoke(all_reports: list[dict], requested: int) -> dict:
    """Verdichtet die Resultate der technischen Smoke-Prüfungen."""
    return {
        "policy_version": POLICY_VERSION,
        "mode": "synthetic_import_docker_without_llm",
        "requested_repositories": requested,
        "passed_repositories": sum(r.get("status") == "smoke_passed" for r in all_reports),
        "results": [{"repository": r.get("repository"), "status": r.get("status"),
                     "reason": r.get("reason", ""),
                     "cases": r.get("synthetic_import_smoke", {}).get("cases", [])}
                    for r in all_reports],
        "meaning": "Nur synthetischer Python-Import und Patchtransport; keine LLM-Qualität",
    }


def summarize(all_reports: list[dict], requested: int) -> dict:
    """Erstellt eine Gesamtauswertung der Reviewer-Kalibrierfälle."""
    completed = [r for r in all_reports if r.get("status") == "completed"]
    assessments = [r[k] for r in completed for k in ("known_good", "known_faulty")]
    completed_count = sum(a.get("verdict_correct") is not None for a in assessments)
    accurate = sum(a.get("verdict_correct") is True for a in assessments)
    discriminatory = sum(r.get("discrimination", {}).get("discriminates") is True for r in completed)
    return {
        "policy_version": POLICY_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_repositories": requested,
        "completed_repositories": len(completed),
        "intended_assessments": requested * 2,
        "completed_assessments": completed_count,
        "correct_review_decisions": accurate,
        "incorrect_review_decisions": completed_count - accurate,
        "false_accepts_of_faulty_patches": sum(
            r.get("known_faulty", {}).get("review_status") == "accepted" for r in completed),
        "false_rejections_of_correct_patches": sum(
            r.get("known_good", {}).get("review_status") == "needs_revision" for r in completed),
        "assessments_with_test_cases": sum(bool(a.get("test_comparisons")) for a in assessments),
        "assessments_with_comparable_test_cases": sum(
            any(c.get("comparison") in {"improved", "unresolved", "preserved", "regression"}
                for c in a.get("test_comparisons", [])) for a in assessments),
        "test_plans_that_distinguished_candidates": discriminatory,
        "model_calls": sum(r.get("metrics", {}).get("model_calls", 0) for r in all_reports),
        "total_tokens": sum(r.get("metrics", {}).get("total_tokens", 0) for r in all_reports),
        "results": [{
            "repository": r.get("repository"), "instance_id": r.get("instance_id"),
            "status": r.get("status"),
            "good_verdict": r.get("known_good", {}).get("review_status"),
            "faulty_verdict": r.get("known_faulty", {}).get("review_status"),
            "good_correct": r.get("known_good", {}).get("verdict_correct"),
            "faulty_correct": r.get("known_faulty", {}).get("verdict_correct"),
            "test_discrimination": r.get("discrimination", {}).get("discriminates"),
            "tokens": r.get("metrics", {}).get("total_tokens", 0),
            "reason": r.get("reason", ""),
        } for r in all_reports],
        "meaning": "Nur synthetische, vom Haupt-Testsplit unabhängige Qualitätskalibrierung; keine echte SWE-bench-Lösung gemessen",
    }


def save_json(path: Path, data: dict) -> None:
    """Schreibt einen Kalibrierbericht als strukturierte UTF-8-JSON-Datei."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tempfile_path = path.with_name(path.name + ".tmp")
    tempfile_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tempfile_path.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Steuert die unabhängige Reviewer-Kalibrierung über CLI-Argumente.

    Führt ausgewählte Fälle aus und erstellt eine dokumentierte Gesamtübersicht."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", action="append", default=[], help="Ein Repository; wiederholbar")
    parser.add_argument("--list", action="store_true", help="Nur 12 künstliche Aufgaben anzeigen, keine Modelle/Docker")
    parser.add_argument("--max-repos", type=int, default=12, help="Maximal N Repositories in diesem Lauf")
    parser.add_argument("--max-total-tokens", type=int, default=100000,
                        help="Lokales Budget je Repo-Paar, NICHT Hauptbenchmark-Budget (1000000)")
    parser.add_argument("--rerun", action="store_true", help="Auch abgeschlossene Kalibrierungen erneut ausführen")
    parser.add_argument("--smoke-only", action="store_true",
                        help="Nur Docker-Paketimport mit synthetischem Patch prüfen; KEINE LLM-Aufrufe")
    parser.add_argument("--audit-only", action="store_true",
                        help="Alle Referenzimplementierungen mit Beispielen und unabhängigen Eigenschaftstests prüfen; kein Docker/LLM")
    parser.add_argument("--preflight-dir", type=Path, default=PREFLIGHT_DIRECTORY)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args(argv)
    if args.max_repos < 1 or args.max_total_tokens < 1:
        parser.error("Grenzwerte müssen positiv sein")
    try:
        selected = load_selection(DEFAULT_SELECTION)
        chosen = select_one_per_repo(selected)
        if len(chosen) != 12 or set(chosen) != set(CASE_BY_REPO):
            parser.error("Die feste 12er-Repo-Auswahl stimmt nicht mit dem synthetischen Fallkatalog überein")
        if args.repo:
            unknown = set(args.repo) - set(chosen)
            if unknown:
                parser.error("Unbekannte Repositories: " + ", ".join(sorted(unknown)))
            repos = [repo for repo in chosen if repo in args.repo]
        else:
            repos = list(chosen)
        repos = repos[:args.max_repos]
        print("Reviewer-Qualitätskalibrierung: {} Repositories, {} Kandidaten; ausschließlich synthetisch".format(
            len(repos), 2 * len(repos)), flush=True)
        for repo in repos:
            print("  {:32s} {}".format(repo, CASE_BY_REPO[repo].function))
        if args.list:
            return 0
        if args.audit_only:
            audited = []
            for repo in repos:
                task = CASE_BY_REPO[repo]
                verify_oracle(task)
                audited.append({"repository": repo, "function": task.function,
                                "reference_contract": "passed",
                                "known_faulty_rejected": True})
                print("  [AUDIT_OK] {}".format(repo))
            save_json(args.report_dir / "contract_audit.json", {
                "policy_version": POLICY_VERSION,
                "implementation_sha256": implementation_fingerprint(),
                "audited_repositories": len(audited),
                "results": audited,
                "meaning": "Local oracle checks only; not an LLM review or SWE-bench score",
            })
            print("\nReferenz-Audit: {}/{} bestanden; kein Docker/LLM".format(len(audited), len(repos)))
            return 0
        anchors = {repo: load_preflight_anchor(repo, args.preflight_dir, set(selected)) for repo in repos}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    reports: list[dict] = []
    for i, repo in enumerate(repos, 1):
        anchor = anchors[repo]
        output = args.report_dir / (repo.replace("/", "__") + (".smoke.json" if args.smoke_only else ".json"))
        cached = None
        if output.is_file() and not args.rerun:
            try:
                cached = json.loads(output.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        print("\n[{}/{}] {} ({})".format(i, len(repos), repo, anchor["instance_id"]), flush=True)
        if cached and result_is_current(cached, repo, anchor):
            report = cached
            print("  [CACHE] Bereits abgeschlossene Kalibrierung übersprungen")
        else:
            try:
                report = evaluate_repository(repo, anchor, max_total_tokens=args.max_total_tokens,
                                             smoke_only=args.smoke_only)
            except Exception as exc:
                report = {"policy_version": POLICY_VERSION, "repository": repo,
                          "instance_id": anchor["instance_id"], "status": "error",
                          "reason": "{}: {}".format(type(exc).__name__, str(exc)[:1000])}
            save_json(output, report)
            good = report.get("known_good", {}).get("review_status", "missing")
            faulty = report.get("known_faulty", {}).get("review_status", "missing")
            print("  [{}] GOOD={} FAULTY={} DISCRIMINATION={}".format(
                report.get("status", "unknown").upper(), good, faulty,
                report.get("discrimination", {}).get("discriminates", "not_verified")), flush=True)
        reports.append(report)
        save_json(args.report_dir / ("smoke_summary.json" if args.smoke_only else "summary.json"),
                  summarize_smoke(reports, len(repos)) if args.smoke_only else summarize(reports, len(repos)))

    summary = summarize(reports, len(repos))
    if args.smoke_only:
        smoke_count = sum(r.get("status") == "smoke_passed" for r in reports)
        print("\nSynthetischer Docker-Import: {}/{} Repositories bestanden; kein LLM-Aufruf".format(
            smoke_count, len(repos)))
        return 0 if smoke_count == len(repos) else 2
    print("\nBeendet: {}/{} Repositorypaare; {}/{} Reviewer-Entscheidungen korrekt; "
          "Testplan unterscheidet Kandidaten in {}/{} Fällen".format(
              summary["completed_repositories"], len(repos),
              summary["correct_review_decisions"],
              summary["completed_assessments"],
              summary["test_plans_that_distinguished_candidates"], len(repos)))
    print("Berichte:", args.report_dir.resolve())
    print("ACHTUNG: synthetische Kalibrierung, KEINE gemessene SWE-bench-Reparaturrate")
    return 0 if summary["completed_repositories"] == len(repos) else 2


if __name__ == "__main__":
    sys.exit(main())
