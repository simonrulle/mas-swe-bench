"""Offline-Tests: kein Docker, keine API, keine SWE-bench-Daten."""
import unittest

from core.baseline_tests import case_results, compare_cases, format_comparison


class BaselineComparisonTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            "t::one": {"status": "passed"},
            "t::old_failure": {"status": "failed", "failure_kind": "failure", "message": "TypeError: old pytest API"},
            "t::skipped": {"status": "skipped"},
        }

    def test_identical_existing_failure_is_not_new(self):
        outcome = compare_cases(self.baseline, self.baseline)
        self.assertTrue(outcome["no_new_regressions"])
        self.assertEqual(outcome["baseline_failed_count"], 1)
        self.assertIn("nicht vollständig grün", format_comparison(outcome))

    def test_new_failure_blocks(self):
        after = dict(self.baseline, **{"t::one": {"status": "failed", "failure_kind": "failure", "message": "bad"}})
        outcome = compare_cases(self.baseline, after)
        self.assertFalse(outcome["no_new_regressions"])
        self.assertEqual(outcome["new_failures"], ["t::one"])

    def test_changed_existing_error_blocks(self):
        after = dict(self.baseline, **{"t::old_failure": {"status": "failed", "failure_kind": "failure", "message": "different"}})
        outcome = compare_cases(self.baseline, after)
        self.assertFalse(outcome["no_new_regressions"])
        self.assertEqual(outcome["changed_failures"], ["t::old_failure"])

    def test_missing_test_blocks(self):
        outcome = compare_cases(self.baseline, {"t::one": {"status": "passed"}})
        self.assertFalse(outcome["no_new_regressions"])
        self.assertCountEqual(outcome["missing_tests"], ["t::old_failure", "t::skipped"])

    def test_new_skip_blocks(self):
        after = dict(self.baseline, **{"t::one": {"status": "skipped"}})
        outcome = compare_cases(self.baseline, after)
        self.assertFalse(outcome["no_new_regressions"])
        self.assertEqual(outcome["newly_skipped"], ["t::one"])

    def test_fixed_failure_is_improvement(self):
        after = dict(self.baseline, **{"t::old_failure": {"status": "passed"}})
        outcome = compare_cases(self.baseline, after)
        self.assertTrue(outcome["no_new_regressions"])
        self.assertEqual(outcome["repaired_baseline_failures"], ["t::old_failure"])

    def test_new_failing_dynamic_test_blocks(self):
        after = dict(self.baseline, **{"t::new": {"status": "failed", "failure_kind": "failure", "message": "unexpected"}})
        outcome = compare_cases(self.baseline, after)
        self.assertFalse(outcome["no_new_regressions"])
        self.assertEqual(outcome["new_failures"], ["t::new"])

    def test_parse_junit(self):
        xml = b'''<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="0" failures="1" skipped="1" tests="3">
<testcase classname="test_requests.RequestsTestCase" name="test_one" time="0.1"/>
<testcase classname="test_requests.RequestsTestCase" name="test_old" time="0.1"><failure message="TypeError: old pytest API">traceback</failure></testcase>
<testcase classname="test_requests.RequestsTestCase" name="test_skip" time="0.1"><skipped message="not relevant"/></testcase>
</testsuite></testsuites>'''
        cases = case_results(xml)
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases["test_requests.RequestsTestCase::test_old"]["status"], "failed")

    def test_reject_duplicate_ids(self):
        xml = b'<testsuite><testcase classname="A" name="x"/><testcase classname="A" name="x"/></testsuite>'
        with self.assertRaises(ValueError):
            case_results(xml)

    def test_reject_empty_junit(self):
        with self.assertRaises(ValueError):
            case_results(b'<testsuite tests="0"/>')


if __name__ == "__main__":
    unittest.main()


class DockerReportOfflineTests(unittest.TestCase):
    """Simuliert docker run: verifiziert die Verdrahtung ohne Netzwerk/Docker."""

    def test_failed_raw_tests_can_have_no_new_regressions(self):
        import pathlib
        from types import SimpleNamespace
        from unittest.mock import patch
        from contextlib import contextmanager
        import core.docker_test_runner as docker_runner
        from core.internal_test_service import TestServiceOptions

        xml = (b'<testsuite errors="0" failures="1" tests="2">'
               b'<testcase classname="suite" name="ok"/>'
               b'<testcase classname="suite" name="old"><failure message="TypeError: old pytest API"/></testcase>'
               b'</testsuite>')
        cases = case_results(xml)

        @contextmanager
        def fake_service(config):
            yield TestServiceOptions(("--network", "none"))

        def fake_run(command, **kwargs):
            mount = next(arg for arg in command if isinstance(arg, str) and arg.startswith("type=bind,src=") and ",dst=/agent-metadata" in arg)
            directory = pathlib.Path(mount.removeprefix("type=bind,src=").removesuffix(",dst=/agent-metadata"))
            (directory / "junit.xml").write_bytes(xml)
            return SimpleNamespace(returncode=1, stdout="1 failed, 1 passed", stderr="")

        with patch.object(docker_runner, "get_test_config", return_value={"tests": "test_requests.py", "image": "image"}), \
             patch.object(docker_runner, "_changed_python_files", return_value=[]), \
             patch.object(docker_runner, "internal_test_service", fake_service), \
             patch.object(docker_runner.subprocess, "run", fake_run):
            result = docker_runner.run_docker_tests(
                "/tmp", "psf__requests-2317", baseline_record={"cases": cases},
            )
        self.assertEqual(result.status, "passed")
        self.assertEqual(result.raw_status, "failed")
        self.assertTrue(result.comparison["no_new_regressions"])
        self.assertIn("nicht vollständig grün", result.output)
