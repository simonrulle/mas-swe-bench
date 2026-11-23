"""Unittests ohne Docker, LangGraph, Hugging Face oder OpenAI."""
from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import results
from benchmark.communication import event_from_update, official_result_complete


class CommunicationLogOffline(unittest.TestCase):
    def test_analyst_message_and_tools(self):
        messages = [
            SimpleNamespace(type="human", content="Issue", tool_calls=[]),
            SimpleNamespace(type="ai", content="", tool_calls=[{"name": "read_file"}]),
            SimpleNamespace(type="tool", content="Quellcode", tool_calls=[]),
            SimpleNamespace(type="ai", content="Fehler liegt in X", tool_calls=[]),
        ]
        event = event_from_update("analyst", {"messages": messages}, sequence=1, elapsed_seconds=1.5)
        self.assertEqual(event["agent_message"], "Fehler liegt in X")
        self.assertEqual(event["tools_called"], ["read_file"])
        self.assertNotIn("Issue", str(event))

    def test_supervisor_and_evaluator_reason(self):
        sup = event_from_update("supervisor", {
            "next_agent": "coder", "supervisor_reason": "Patch braucht Überarbeitung"
        }, sequence=2, elapsed_seconds=2.4)
        self.assertEqual(sup["next_agent"], "coder")
        self.assertEqual(sup["reason"], "Patch braucht Überarbeitung")
        evaluator = event_from_update("evaluator", {
            "review_status": "needs_revision", "review_feedback": "Test fehlt"
        }, sequence=3, elapsed_seconds=3.7)
        self.assertEqual(evaluator["review_feedback"], "Test fehlt")

    def test_testfeedback_is_not_misreported(self):
        event = event_from_update("tester", {
            "test_status": "limited", "test_output": "Keine Regressionstests verfügbar",
            "issue_reproduction_status": "passed",
        }, sequence=4, elapsed_seconds=5)
        self.assertEqual(event["test_status"], "limited")
        self.assertEqual(event["issue_reproduction_status"], "passed")


class EvaluationGateOffline(unittest.TestCase):
    def test_true_and_false_are_complete(self):
        for value in (True, False):
            with self.subTest(value=value):
                self.assertTrue(official_result_complete({
                    "run_status": "completed", "evaluation": {
                        "status": "evaluated", "swe_bench_resolved": value,
                    }
                }))

    def test_missing_and_failed_evaluation_are_not_complete(self):
        for status, resolved in (("not_evaluated", None), ("evaluated", None), ("evaluated", "False")):
            with self.subTest(status=status, resolved=resolved):
                self.assertFalse(official_result_complete({
                    "run_status": "completed", "evaluation": {
                        "status": status, "swe_bench_resolved": resolved,
                    }
                }))
        self.assertFalse(official_result_complete({
            "run_status": "aborted", "evaluation": {"status": "evaluated", "swe_bench_resolved": False},
        }))


class ArchiveSeparationOffline(unittest.TestCase):
    def test_dev_goes_to_subfolder_and_test_to_archive_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "results"
            archive = root / "Archiv"
            root.mkdir()
            with patch.object(results, "RESULTS_DIRECTORY", root), patch.object(results, "ARCHIVE_DIRECTORY", archive):
                for dev, filename in ((True, "dev.json"), (False, "test.json")):
                    src = root / filename
                    src.write_text("{}", encoding="utf-8")
                    archived = results.archive_result(src, dev=dev)
                    self.assertEqual(archived.parent, archive / "Vorstudie" if dev else archive)
                self.assertEqual(len(list(archive.glob("*.json"))), 1)
                self.assertEqual(len(list((archive / "Vorstudie").glob("*.json"))), 1)

    def test_saving_new_result_does_not_archive_incomplete_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "results"
            archive = root / "Archiv"
            root.mkdir()
            older = root / "previous.json"
            older.write_text('{"evaluation": {"status": "not_evaluated"}}', encoding="utf-8")
            with patch.object(results, "RESULTS_DIRECTORY", root), patch.object(results, "ARCHIVE_DIRECTORY", archive):
                new = results.save_result({
                    "architecture": "cyclic", "instance_id": "repo__task-123", "run_id": "20261123T100000Z_abcdef12",
                })
                self.assertTrue(new.exists())
                self.assertTrue(older.exists())
                self.assertEqual(len(list(archive.glob("*.json"))), 0)


class DuplicateGateOffline(unittest.TestCase):
    def test_existing_main_trial_blocks_duplicate_and_other_instance_allowed(self):
        # Funktion isoliert aus der Runner-Datei testen: Keine teuren Abhängigkeiten laden.
        runner_path = Path(__file__).resolve().parents[1] / "benchmark" / "runner.py"
        tree = ast.parse(runner_path.read_text(encoding="utf-8"))
        fun = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_new_main_run")
        code = compile(ast.Module(body=[fun], type_ignores=[]), str(runner_path), "exec")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "results"
            archive = root / "Archiv"
            archive.mkdir(parents=True)
            existing = archive / "cyclic__repo__task-123__old.json"
            existing.write_text(json.dumps({"split": "test", "instance_id": "repo__task-123"}), encoding="utf-8")
            namespace = {
                "RESULTS_DIRECTORY": root, "ARCHIVE_DIRECTORY": archive,
                "load_selection": lambda: ["repo__task-123", "repo__task-456"],
                "json": json, "FileExistsError": FileExistsError,
            }
            exec(code, namespace)
            validate = namespace["validate_new_main_run"]
            with self.assertRaises(FileExistsError):
                validate("repo__task-123", "cyclic", "test")
            validate("repo__task-123", "sequential", "test")
            validate("repo__task-456", "cyclic", "test")
            validate("repo__not-selected-777", "cyclic", "dev")
            with self.assertRaises(ValueError):
                validate("repo__not-selected-777", "cyclic", "test")


if __name__ == "__main__":
    unittest.main()
