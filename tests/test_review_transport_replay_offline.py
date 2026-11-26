"""Regression für ASCII-Container, Review-Integrität und archiviertes Replay.

Kein Docker, kein LLM, keine offiziellen Benchmarktests im Unit-Test.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.review_integrity import classify_review_execution, infrastructure_problem
from benchmark.replay_review_tests import _stored_cases, replay
from core.review_test_runner import RESULT_PREFIX, TestCase, _read_results, _test_driver


def _git(folder: Path, *cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *cmd], cwd=folder, text=True,
                          capture_output=True, check=True, timeout=15)


class TransportASCII(unittest.TestCase):
    def _execute(self, cases):
        # Erzwingt die alte ASCII-Standardausgabe eines historischen Testbeds.
        # Der Host-Code selbst darf UTF-8 behalten; nur die Ergebniszeile muss
        # garantiert ASCII sein.
        env = dict(os.environ, PYTHONIOENCODING="ascii:strict")
        cp = subprocess.run([sys.executable, "-c", _test_driver(cases)],
                            env=env, text=True, capture_output=True,
                            check=False, timeout=30)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        results = _read_results(cp.stdout, len(cases))
        self.assertIsNotNone(results)
        self.assertTrue(any(line.startswith(RESULT_PREFIX) for line in cp.stdout.splitlines()))
        self.assertTrue(cp.stdout.isascii(), cp.stdout)
        return results

    def test_unicode_case_names_and_failed_assertions_survive_ascii_stdout(self):
        cases = [
            TestCase("Gültige leere Achsen", "Rückgabe ohne Ärger", "reproduction",
                     "assert False, 'Böse Überraschung: äöü → 🚀'"),
            TestCase("Matrixgröße geprüft", "Invariante", "invariant", "assert 3 > 2"),
        ]
        results = self._execute(cases)
        self.assertEqual([r["status"] for r in results], ["failed", "passed"])
        self.assertEqual(results[0]["name"], "Gültige leere Achsen")
        self.assertIn("AssertionError", results[0]["detail"])
        self.assertNotIn("UnicodeEncodeError", results[0]["detail"])

    def test_python36_generated_driver_parses_and_escapes_non_ascii(self):
        import ast
        script = _test_driver([TestCase("Übung", "Überprüfung", "invariant", "assert True")])
        ast.parse(script, feature_version=(3, 6))
        self.assertIn("json.dumps(results, ensure_ascii=True)", script)
        self.assertEqual(self._execute([TestCase("Übung", "Überprüfung", "invariant", "assert True")])[0]["name"], "Übung")


class ExecutionIntegrity(unittest.TestCase):
    def test_planned_test_transport_error_is_not_success(self):
        for verdict in ("accepted", "needs_revision"):
            state = {"review_status": verdict, "test_status": "unavailable",
                     "review_test_evidence": {"reason": "UnicodeEncodeError: ASCII-Ausgabe"}}
            self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")
            self.assertIn("UnicodeEncodeError", infrastructure_problem(state, strict=True))
            self.assertIsNone(infrastructure_problem(state, strict=False))

    def test_invalid_test_plan_is_separate_from_infrastructure(self):
        state = {"review_status": "accepted", "test_status": "invalid_plan"}
        self.assertEqual(classify_review_execution(state), "test_plan_invalid")
        self.assertIsNone(infrastructure_problem(state, strict=True))

    def test_inconclusive_executed_tests_are_not_infrastructure_failure(self):
        state = {"review_status": "needs_revision", "test_status": "inconclusive",
                 "review_test_evidence": {"cases": [
                     {"comparison": "baseline_already_passed"}]}}
        self.assertEqual(classify_review_execution(state), "tests_executed")
        self.assertIsNone(infrastructure_problem(state, strict=True))

    def test_all_environment_errors_are_treated_as_infrastructure_failure(self):
        state = {"review_status": "accepted", "test_status": "inconclusive",
                 "review_test_evidence": {"cases": [
                     {"comparison": "inconclusive_environment"},
                     {"comparison": "inconclusive_environment"}]}}
        self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")
        self.assertIsNotNone(infrastructure_problem(state, strict=True))

    def test_no_patch_no_review_does_not_become_infrastructure_failure(self):
        state = {"review_status": "not_run", "test_status": "unavailable"}
        self.assertEqual(classify_review_execution(state), "not_run")
        self.assertIsNone(infrastructure_problem(state, strict=True))

    def test_runner_applies_gate_before_official_evaluation(self):
        source = (Path(__file__).resolve().parents[1] / "benchmark" / "runner.py").read_text()
        before_export = source.index('            # Patch vor dem Löschen')
        gate = source.index('problem = infrastructure_problem(final_state, strict=require_review_tests)')
        self.assertLess(gate, before_export)
        self.assertIn('require_review_tests=args.require_review_image', source)
        self.assertIn('review_test_infrastructure_error', source)
        self.assertIn('if (result["run_status"] == "completed" and result.get("patch", "").strip()', source)


class StoredReplay(unittest.TestCase):
    @staticmethod
    def entry(code: str):
        return {"name": "Reproduktion ä", "category": "reproduction",
                "requirement": "Eine Assertion", "code": code,
                "sha256": hashlib.sha256(code.encode()).hexdigest()}

    def test_unchanged_generation_required(self):
        saved = {"evaluation": {"review_test_evidence": {"generated_tests": [self.entry("assert 2 == 3")]}}}
        self.assertEqual(_stored_cases(saved)[0].name, "Reproduktion ä")
        saved["evaluation"]["review_test_evidence"]["generated_tests"][0]["code"] = "assert True"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            _stored_cases(saved)

    def test_replay_uses_saved_patch_without_modifying_original_or_running_llm(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache" / "demo__repo"
            cache.mkdir(parents=True)
            _git(cache, "init", "-q")
            _git(cache, "config", "user.email", "test@example.invalid")
            _git(cache, "config", "user.name", "Test")
            (cache / "file.py").write_text("VALUE = 1\n", encoding="utf-8")
            _git(cache, "add", "file.py")
            _git(cache, "commit", "-qm", "base")
            sha = _git(cache, "rev-parse", "HEAD").stdout.strip()
            (cache / "file.py").write_text("VALUE = 2\n", encoding="utf-8")
            patch_text = _git(cache, "diff", "--no-ext-diff", "--binary", sha, "--", ".").stdout
            _git(cache, "restore", "file.py")
            data = {"run_id": "pilot-abc", "instance_id": "demo__repo-123", "repository": "demo/repo",
                    "base_commit": sha, "architecture": "cyclic", "patch": patch_text,
                    "evaluation": {"review_test_evidence": {
                        "status": "unavailable", "image_id": "sha256:demo",
                        "generated_tests": [self.entry("assert 1 == 2")]}}}
            original = root / "original.json"
            original.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            before = hashlib.sha256(original.read_bytes()).digest()
            captured = {}
            def run(repo_path, iid, cases, **kwargs):
                captured["patched_code"] = (Path(repo_path) / "file.py").read_text(encoding="utf-8")
                captured["instance_id"] = iid
                return {"status": "improvement_observed", "cases": [], "image_id": "sha256:demo"}
            with patch('benchmark.replay_review_tests.check_image', return_value=("fake-image", "sha256:demo")), \
                 patch('benchmark.replay_review_tests.check_review_environment', return_value=(True, "ok")), \
                 patch('benchmark.replay_review_tests.run_generated_tests', side_effect=run) as fake:
                report = replay(original, report_dir=root / "reports", cache_root=root / "cache")
            fake.assert_called_once()
            self.assertEqual(captured["patched_code"], "VALUE = 2\n")
            self.assertEqual(report["original_test_status"], "unavailable")
            self.assertEqual(report["replayed_test_status"], "improvement_observed")
            self.assertEqual(report["model_calls"], 0)
            self.assertFalse(report["official_evaluation_invoked"])
            self.assertTrue(Path(report["saved_report"]).is_file())
            self.assertEqual(hashlib.sha256(original.read_bytes()).digest(), before)
            self.assertEqual((cache / "file.py").read_text(), "VALUE = 1\n")

    def test_replay_rejects_tampered_and_missing_data(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text(json.dumps({"architecture":"cyclic","instance_id":"demo__repo-1","repository":"demo/repo",
                                        "base_commit":"bad","patch":"diff --git ...",
                                        "evaluation":{"review_test_evidence":{}}}))
            with self.assertRaisesRegex(ValueError, "Basis-Commit"):
                replay(path, report_dir=Path(temp))


if __name__ == "__main__":
    unittest.main()
