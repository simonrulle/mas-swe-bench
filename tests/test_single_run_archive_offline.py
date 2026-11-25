"""Offline checks for the three-JSON archive bundle; no APIs or Docker."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import results


def create_run(project_root: Path, *, instance: str = "astropy__astropy-12907",
               architecture: str = "cyclic", split: str = "test",
               run_id: str = "20261125T070000Z_abc12345", resolved: bool = True) -> tuple[Path, Path, Path]:
    result_dir = project_root / "results"
    result_dir.mkdir(exist_ok=True)
    eval_id = f"mas_eval_{run_id}"
    model_name = f"mas_{architecture}_gpt-6.2-sol"
    report = (project_root / "logs" / "run_evaluation" / eval_id / model_name /
              instance / "report.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({instance: {"resolved": resolved}}), encoding="utf-8")
    summary = project_root / f"{model_name}.{eval_id}.json"
    summary.write_text(json.dumps({"completed_instances": 1, "resolved_instances": int(resolved)}), encoding="utf-8")
    source = result_dir / f"{architecture}__{instance}__{run_id}.json"
    source.write_text(json.dumps({
        "instance_id": instance, "architecture": architecture, "run_id": run_id,
        "model": "gpt-6.2-sol", "split": split, "run_status": "completed",
        "evaluation": {
            "status": "evaluated", "swe_bench_resolved": resolved,
            "official_run_id": eval_id,
            "official_report_path": str(report.relative_to(project_root)),
        },
        "metrics": {"repair_success": resolved, "total_tokens": 123, "model_calls": 4},
    }), encoding="utf-8")
    return source, report, summary


class ArchiveBundleOffline(unittest.TestCase):
    def _patch_dirs(self, project_root: Path):
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch.object(results, "RESULTS_DIRECTORY", project_root / "results"))
        stack.enter_context(patch.object(results, "ARCHIVE_DIRECTORY", project_root / "results" / "Archiv"))
        return stack

    def test_all_three_reports_are_moved_into_named_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, report, summary = create_run(root)
            with self._patch_dirs(root):
                destination = results.archive_result(source)
                loaded = results.load_results(include_archive=True)
            expected = root / "results" / "Archiv" / "astropy__astropy-12907_cyclic"
            self.assertEqual(destination.parent, expected)
            self.assertEqual(sorted(p.name for p in expected.glob("*.json")), sorted([
                source.name, "swebench_instance_report.json", "swebench_summary.json",
            ]))
            self.assertFalse(source.exists())
            self.assertFalse(report.exists())
            self.assertFalse(summary.exists())
            archived_json = json.loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(archived_json["evaluation"]["official_report_path"],
                             str((expected / "swebench_instance_report.json").relative_to(root)))
            self.assertEqual(archived_json["evaluation"]["official_summary_path"],
                             str((expected / "swebench_summary.json").relative_to(root)))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["metrics"]["total_tokens"], 123)

    def test_officially_unresolved_false_is_archived(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, _, _ = create_run(root, resolved=False)
            with self._patch_dirs(root):
                destination = results.archive_result(source)
            self.assertFalse(json.loads(destination.read_text(encoding="utf-8"))["evaluation"]["swe_bench_resolved"])

    def test_second_dev_run_gets_suffix_and_preserves_first(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self._patch_dirs(root):
                one, _, _ = create_run(root, split="dev")
                first = results.archive_result(one, dev=True)
                two, _, _ = create_run(root, split="dev", run_id="20261125T073000Z_def56789")
                second = results.archive_result(two, dev=True)
            self.assertEqual(first.parent.name, "astropy__astropy-12907_cyclic")
            self.assertEqual(second.parent.name, "astropy__astropy-12907_cyclic__20261125T073000Z_def56789")
            self.assertEqual(first.parent.parent.name, "Vorstudie")
            self.assertTrue(first.exists() and second.exists())
            self.assertEqual(len(list((root / "results" / "Archiv" / "Vorstudie").rglob("*.json"))), 6)

    def test_missing_swebench_summary_keeps_all_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, report, summary = create_run(root)
            summary.unlink()
            with self._patch_dirs(root):
                with self.assertRaises(FileNotFoundError):
                    results.archive_result(source)
            self.assertTrue(source.exists() and report.exists())
            self.assertFalse((root / "results" / "Archiv" / "astropy__astropy-12907_cyclic").exists())

    def test_mismatching_official_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, report, summary = create_run(root)
            report.write_text(json.dumps({"astropy__astropy-12907": {"resolved": False}}))
            with self._patch_dirs(root):
                with self.assertRaises(ValueError):
                    results.archive_result(source)
            self.assertTrue(source.exists() and report.exists() and summary.exists())

    def test_incomplete_run_must_not_be_archived(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, report, summary = create_run(root)
            entry = json.loads(source.read_text())
            entry["evaluation"]["status"] = "not_evaluated"
            source.write_text(json.dumps(entry))
            with self._patch_dirs(root):
                with self.assertRaises(ValueError):
                    results.archive_result(source)
            self.assertTrue(source.exists() and report.exists() and summary.exists())

    def test_does_not_archive_files_outside_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            outside = root / "outside.json"
            outside.write_text('{}')
            (root / "results").mkdir()
            with self._patch_dirs(root):
                with self.assertRaises(ValueError):
                    results.archive_result(outside)

    def test_failed_copy_does_not_move_or_delete_source_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, report, summary = create_run(root)
            with self._patch_dirs(root), patch.object(results.shutil, "copy2", side_effect=OSError("Simulierter Kopierfehler")):
                with self.assertRaises(OSError):
                    results.archive_result(source)
            self.assertTrue(source.exists() and report.exists() and summary.exists())
            archive = root / "results" / "Archiv"
            self.assertFalse((archive / "astropy__astropy-12907_cyclic").exists())
            self.assertFalse(list(archive.glob("*.staging-*")))

    def test_loading_main_results_excludes_dev_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self._patch_dirs(root):
                source, _, _ = create_run(root, split="dev")
                results.archive_result(source, dev=True)
                source2, _, _ = create_run(root, split="test", instance="django__django-12345")
                results.archive_result(source2)
                loaded = results.load_results(include_archive=True)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["instance_id"], "django__django-12345")

    def test_existing_archive_folder_kept_and_new_run_gets_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "results" / "Archiv" / "astropy__astropy-12907_cyclic"
            archive.mkdir(parents=True)
            marker = archive / "important.txt"
            marker.write_text("Do not overwrite")
            source, _, _ = create_run(root)
            with self._patch_dirs(root):
                destination = results.archive_result(source)
            self.assertEqual(marker.read_text(), "Do not overwrite")
            self.assertIn("20261125T070000Z_abc12345", destination.parent.name)


if __name__ == "__main__":
    unittest.main()
