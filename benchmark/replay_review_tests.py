"""Kostenloses diagnostisches Replay eines bereits archivierten internen Reviews.

Nutzt ausschließlich die im Agenten-Ergebnis-JSON gespeicherten, selbst erzeugten
Testfälle und den gespeicherten Patch. Kein LLM, kein HuggingFace-Dataset, kein
SWE-bench-Harness, keine offiziellen Testdaten. Der frühere Benchmarklauf und
dessen Resultate werden niemals geändert. Replay ist KEINE unabhängige Evaluation.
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

from benchmark.repository import (
    get_patch, get_repository_cache_path, isolated_worktree, verify_base_commit,
)
from core.review_test_runner import (
    TestCase, check_image, check_review_environment, run_generated_tests, validate_cases,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "workspace_repos" / "cache"
REPORT_DIR = ROOT / "results" / "Vorstudie" / "review_test_replays"
REPLAY_VERSION = "isolated-saved-review-replay-v1"


def _stored_cases(result: dict) -> list[TestCase]:
    evidence = result.get("evaluation", {}).get("review_test_evidence") or {}
    if not isinstance(evidence, dict):
        raise ValueError("Kein gültiges review_test_evidence-Objekt")
    entries = evidence.get("generated_tests")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Im Ergebnis-JSON sind keine generierten Verhaltenstests enthalten")
    cases = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Ungültiger generierter Testfall")
        code = item.get("code", "")
        if (not isinstance(code, str)
                or hashlib.sha256(code.encode("utf-8")).hexdigest() != item.get("sha256")):
            raise ValueError("Generierter Test hat keinen gültigen SHA-256-Quellhash")
        cases.append(TestCase(name=item.get("name", ""),
                              requirement=item.get("requirement", ""),
                              category=item.get("category", ""), code=code))
    accepted, errors = validate_cases(cases)
    if errors or len(accepted) != len(cases):
        raise ValueError("Gespeicherte Tests verstoßen gegen die Testpolicy: " + repr(errors))
    return accepted


def replay(result_path: Path, *, report_dir: Path = REPORT_DIR,
           cache_root: Path = CACHE_ROOT) -> dict:
    original_bytes = result_path.read_bytes()
    data = json.loads(original_bytes)
    iid = data.get("instance_id", "")
    repo = data.get("repository", "")
    commit = data.get("base_commit", "")
    patch = data.get("patch", "")
    if data.get("architecture") not in ("sequential", "cyclic", "supervisor"):
        raise ValueError("Ungültige Architektur im gespeicherten Lauf")
    if not isinstance(iid, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-[0-9]+", iid):
        raise ValueError("Ungültige gespeicherte Instanz-ID")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError("Ungültiger gespeicherter Basis-Commit")
    if not isinstance(patch, str) or not patch.startswith("diff --git "):
        raise ValueError("Kein Git-Patch im gespeicherten Lauf")
    cases = _stored_cases(data)
    source = get_repository_cache_path(repo, cache_root)
    if not source.is_dir():
        raise RuntimeError(f"Repository-Cache fehlt: {source}")
    actual_base = verify_base_commit(source, commit)
    image, image_id = check_image(iid)
    expected_image_id = (data.get("evaluation", {}).get("review_test_evidence") or {}).get("image_id", "")
    if not image or (expected_image_id and expected_image_id != image_id):
        raise RuntimeError("Docker-Image fehlt oder Image-ID weicht vom ursprünglichen Lauf ab")

    with isolated_worktree(source, commit=actual_base) as (worktree, _):
        compatible, reason = check_review_environment(worktree, image)
        if not compatible:
            raise RuntimeError("Historische Docker-Umgebung ist nicht kompatibel: " + reason)
        # Nur die im Ergebnis gespeicherten Änderungen, keine offiziellen
        # SWE-bench-Testpatches. Der Git-Worktree ist temporär und wegwerfbar.
        for options in (("--check", "--binary"), ("--binary",)):
            cp = subprocess.run(["git", "apply", *options, "-"], input=patch,
                                cwd=worktree, text=True, capture_output=True,
                                timeout=30, check=False)
            if cp.returncode:
                raise RuntimeError("Gespeicherter Patch lässt sich nicht anwenden: " + cp.stderr[-900:])
        if get_patch(worktree, actual_base).strip() != patch.strip():
            raise RuntimeError("Gespeicherter Patch und isolierter Git-Diff stimmen nicht überein")
        evidence = run_generated_tests(worktree, iid, cases,
                                       prepared_image=image, image_id=image_id)

    old_evidence = data.get("evaluation", {}).get("review_test_evidence") or {}
    report = {
        "policy_version": REPLAY_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": data.get("run_id"),
        "source_result_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "instance_id": iid,
        "architecture": data.get("architecture"),
        "base_commit": actual_base,
        "image_id": image_id,
        "saved_test_count": len(cases),
        "original_test_status": old_evidence.get("status"),
        "replayed_test_status": evidence.get("status"),
        "replayed_test_evidence": evidence,
        "original_result_unchanged": True,
        "official_evaluation_invoked": False,
        "model_calls": 0,
        "meaning": "Nur interner Testadapter-Replay; kein weiterer Benchmarklauf und keine unabhängige Leistungsmessung",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    filename = f"{data.get('architecture', 'unknown')}__{iid}__{stamp}.json"
    path = report_dir / filename
    with path.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    report["saved_report"] = str(path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", type=Path, required=True,
                        help="Gespeichertes Agentenlauf-JSON, nicht die offizielle SWE-bench-Summary")
    args = parser.parse_args()
    try:
        report = replay(args.result_json)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"[REPLAY-ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(f"[REPLAY] {report['architecture']} / {report['instance_id']}: "
          f"{report['original_test_status']} -> {report['replayed_test_status']}")
    print(f"[REPLAY] Report: {report['saved_report']}")
    print("[REPLAY] Keine Modellaufrufe, keine offizielle SWE-bench-Evaluation, "
          "ursprüngliche Ergebnisdatei unverändert")
    if report["replayed_test_status"] == "unavailable":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
