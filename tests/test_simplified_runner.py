"""Offline checks for automatic repository-test selection and limited feedback.

No OpenAI requests, Docker containers, SWE-bench datasets or downloads.
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.docker_test_runner import (
    TEST_CONFIGS,
    configure_internal_tests,
    detect_repository_tests,
)

# In the real WSL project LangGraph is installed. Permit local offline checks
# without LangGraph by providing only the AgentState type alias.
try:
    import core.state
except ModuleNotFoundError as exc:
    if exc.name not in {"langgraph", "langchain_core"}:
        raise
    state_stub = types.ModuleType("core.state")
    state_stub.AgentState = dict
    sys.modules["core.state"] = state_stub

from core.test_runner import tester_node


class AutomaticTestDiscovery(unittest.TestCase):
    def test_prefers_test_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tests").mkdir()
            (root / "tests" / "test_work.py").write_text("def test_ok(): pass\n")
            self.assertEqual(detect_repository_tests(root), "tests")

    def test_finds_historical_root_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "test_requests.py").write_text("def test_ok(): pass\n")
            self.assertEqual(detect_repository_tests(root), "test_requests.py")

    def test_does_not_guess_from_source_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "src").mkdir()
            (root / "src" / "test_internal.py").write_text("def test_ok(): pass\n")
            self.assertIsNone(detect_repository_tests(root))

    def test_auto_configuration_offline(self):
        instance_id = "myorg__myrepo-987654"
        with tempfile.TemporaryDirectory() as folder:
            try:
                config = configure_internal_tests(instance_id, Path(folder))
                self.assertEqual(config["tests"], "")
                self.assertIn("myorg_1776_myrepo-987654", config["image"])
            finally:
                TEST_CONFIGS.pop(instance_id, None)

    def test_known_profile_is_not_replaced(self):
        instance_id = "myorg__myrepo-987653"
        TEST_CONFIGS[instance_id] = {"tests": "custom-tests", "image": "local:test"}
        try:
            with tempfile.TemporaryDirectory() as folder:
                config = configure_internal_tests(instance_id, Path(folder))
                self.assertEqual(config["tests"], "custom-tests")
        finally:
            TEST_CONFIGS.pop(instance_id, None)

    def test_requests_service_is_internal(self):
        instance_id = "psf__requests-999999"
        try:
            with tempfile.TemporaryDirectory() as folder:
                config = configure_internal_tests(instance_id, Path(folder))
                self.assertEqual(config["service"], "httpbin")
        finally:
            TEST_CONFIGS.pop(instance_id, None)


class LimitedFeedback(unittest.TestCase):
    def test_no_tests_is_not_reported_as_passed(self):
        state = {
            "repo_path": "/tmp/example",
            "instance_id": "myorg__myrepo-987654",
            "internal_repository_tests_available": False,
        }
        with patch("core.test_runner.validate_current_patch", return_value=SimpleNamespace(
            applicable=True, message="Diff ist gültig"
        )), patch("core.test_runner.read_reproduction", return_value=None), patch(
            "core.test_runner.run_docker_tests",
        ) as docker_tests:
            result = tester_node(state)
        docker_tests.assert_not_called()
        self.assertEqual(result["test_status"], "limited")
        self.assertEqual(result["regression_test_status"], "unavailable")
        self.assertFalse(result["tests_passed"])
        self.assertIn("Nicht zuverlässig verfügbar", result["test_output"])


if __name__ == "__main__":
    unittest.main()

class IndependentEvaluation(unittest.TestCase):
    def test_official_result_updates_same_json(self):
        """Fake the harness response: never call SWE-bench or OpenAI."""
        import json
        from benchmark import evaluate_patch

        instance = "myorg__myrepo-987654"
        architecture = "cyclic"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            py = root / ".venv-swebench" / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("#!python\n")
            result_file = root / "results" / "current.json"
            result_file.parent.mkdir(parents=True)
            result_file.write_text(json.dumps({
                "instance_id": instance,
                "architecture": architecture,
                "run_status": "completed",
                "patch": "diff --git a/a.py b/a.py\\n+changed\\n",
                "split": "dev",
                "model": "model-for-test",
                "metrics": {"repair_success": None},
                "evaluation": {"swe_bench_resolved": None},
            }))

            def fake_harness(command, cwd, check):
                eid = command[command.index("--run_id") + 1]
                report = (root / "logs" / "run_evaluation" / eid /
                          "mas_cyclic_model-for-test" / instance / "report.json")
                report.parent.mkdir(parents=True)
                report.write_text(json.dumps({instance: {"resolved": True}}))
                return SimpleNamespace(returncode=0)

            args = ["evaluate_patch", "--instance-id", instance,
                    "--architecture", architecture, "--result-json", str(result_file),
                    "--swebench-python", str(py)]
            with patch("sys.argv", args), patch("pathlib.Path.cwd", return_value=root), patch(
                "benchmark.evaluate_patch.subprocess.run", side_effect=fake_harness
            ):
                self.assertEqual(evaluate_patch.main(), 0)
            output = json.loads(result_file.read_text())
            self.assertTrue(output["evaluation"]["swe_bench_resolved"])
            self.assertTrue(output["metrics"]["repair_success"])
            self.assertEqual(len(list(result_file.parent.glob("*.json"))), 1)
