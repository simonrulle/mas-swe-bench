"""Offline-Tests für die echte 90-Instanzen-Vorprüfung (keine Docker-/LLM-Aufrufe)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import preflight_review_instances as dut
from benchmark.test_preflight import DEFAULT_SELECTION, load_selection, repository_from_id
from core.review_test_runner import image_name


class InstancePreflight90Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selected = load_selection(DEFAULT_SELECTION)
        cls.fingerprint = dut.implementation_fingerprint()
        cls.selection_hash = dut.selection_fingerprint(cls.selected)

    def test_exact_main_selection_is_90_instances_across_12_repos(self):
        self.assertEqual(len(self.selected), 90)
        dut.validate_main_selection(self.selected)
        self.assertEqual(len(set(map(repository_from_id, self.selected))), 12)
        with self.assertRaises(ValueError):
            dut.validate_main_selection(self.selected[:-1])

    def test_selected_filters_only_main_instances_and_preserve_order(self):
        result = dut.select_requested(self.selected, repos=["django/django"],
                                      instance_ids=[], max_instances=2)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(i.startswith("django__django-") for i in result))
        self.assertEqual(result, [i for i in self.selected if i.startswith("django__django-")][:2])
        with self.assertRaises(ValueError):
            dut.select_requested(self.selected, repos=[], instance_ids=["unknown__unknown-1"], max_instances=1)
        with self.assertRaises(ValueError):
            dut.select_requested(self.selected, repos=[], instance_ids=[], max_instances=0)

    def test_report_path_cannot_escape_report_directory(self):
        path = dut.report_file(Path("reports"), self.selected[0])
        self.assertEqual(path, Path("reports/instances") / (self.selected[0] + ".json"))
        with self.assertRaises(ValueError):
            dut.report_file(Path("reports"), "../../passwd")

    def test_cache_requires_exact_fingerprint_commit_policy_and_selection(self):
        iid = self.selected[0]
        repo = repository_from_id(iid)
        commit = "a" * 40
        report = {
            "status": "passed", "instance_preflight_policy_version": dut.POLICY_VERSION,
            "implementation_fingerprint": self.fingerprint,
            "selection_sha256": self.selection_hash,
            "preflight_policy_version": dut.REPO_PREFLIGHT_POLICY,
            "review_test_policy_version": dut.REVIEW_TEST_POLICY,
            "instance_id": iid, "repository": repo, "base_commit": commit,
            "image": image_name(iid), "image_id": "sha256:old",
            "main_issue_used": False, "official_test_patch_used": False, "model_calls": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            read = lambda: dut._read_matching_report(
                path, iid, repo, commit, self.fingerprint, self.selection_hash)
            self.assertEqual(read(), report)
            self.assertIsNone(dut._read_matching_report(
                path, iid, repo, "b" * 40, self.fingerprint, self.selection_hash))
            self.assertIsNone(dut._read_matching_report(
                path, iid, repo, commit, "other", self.selection_hash))
            self.assertIsNone(dut._read_matching_report(
                path, iid, repo, commit, self.fingerprint, "other"))
            report["model_calls"] = 1
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNone(read())

    def test_stale_image_invalidates_cached_success(self):
        iid = self.selected[0]
        report = {"instance_id": iid, "image_id": "sha256:expected", "repository": "astropy/astropy",
                  "base_commit": "a" * 40}
        with patch.object(dut, "check_image", return_value=(image_name(iid), "sha256:changed")), \
             patch.object(dut, "verify_base_commit") as commit:
            self.assertFalse(dut._cache_is_live(report))
            commit.assert_not_called()

    def test_missing_repository_cache_invalidates_success(self):
        iid = self.selected[0]
        report = {"instance_id": iid, "image_id": "sha256:expected", "repository": "astropy/astropy",
                  "base_commit": "a" * 40}
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(dut, "check_image", return_value=(image_name(iid), "sha256:expected")), \
             patch.object(dut, "CACHE_DIRECTORY", Path(temp)):
            self.assertFalse(dut._cache_is_live(report))

    def test_valid_image_and_commit_allow_cache_resume(self):
        iid = self.selected[0]
        report = {"instance_id": iid, "image_id": "sha256:expected", "repository": "astropy/astropy",
                  "base_commit": "a" * 40}
        with tempfile.TemporaryDirectory() as temp:
            repo_cache = Path(temp) / "astropy__astropy"
            repo_cache.mkdir()
            with patch.object(dut, "check_image", return_value=(image_name(iid), "sha256:expected")), \
                 patch.object(dut, "CACHE_DIRECTORY", Path(temp)), \
                 patch.object(dut, "verify_base_commit", return_value="a" * 40):
                self.assertTrue(dut._cache_is_live(report))

    def test_metadata_loader_restricts_columns_and_verifies_selection(self):
        # Mit gefälschten Dataset-Modulen wird beweisbar kein problem_statement
        # und kein offizieller Testpatch gelesen.
        class FakeSet:
            def __init__(self):
                self.projected = False
            def __len__(self):
                return 300
            def select_columns(self, columns):
                self.projected = True
                self.columns = columns
                return self
            def __iter__(self):
                if not self.projected:
                    raise AssertionError("Ungefilterte Benchmark-Felder gelesen")
                yield {"instance_id": "astropy__astropy-12907", "repo": "astropy/astropy",
                       "base_commit": "a" * 40}
        fake = FakeSet()
        import types
        import sys
        with patch.dict(sys.modules, {"datasets": types.SimpleNamespace(load_dataset=lambda *a, **kw: fake)}):
            result = dut.load_public_metadata(["astropy__astropy-12907"])
        self.assertEqual(fake.columns, ["instance_id", "repo", "base_commit"])
        self.assertEqual(result["astropy__astropy-12907"], ("astropy/astropy", "a" * 40))

    def test_metadata_loader_fails_closed_on_mismatch(self):
        class FakeSet:
            def __len__(self): return 300
            def select_columns(self, columns): return self
            def __iter__(self):
                yield {"instance_id": "astropy__astropy-12907", "repo": "django/django", "base_commit": "a" * 40}
        import types
        import sys
        with patch.dict(sys.modules, {"datasets": types.SimpleNamespace(load_dataset=lambda *a, **kw: FakeSet())}):
            with self.assertRaisesRegex(ValueError, "Repository-Mismatch"):
                dut.load_public_metadata(["astropy__astropy-12907"])

    def test_summary_counts_all_90_even_after_subset(self):
        metadata = {iid: (repository_from_id(iid), "a" * 40) for iid in self.selected}
        records = {iid: {"instance_id": iid, "repository": repo, "base_commit": commit,
                         "status": "not_run"}
                   for iid, (repo, commit) in metadata.items()}
        records[self.selected[0]]["status"] = "passed"
        summary = dut._summarize(self.selected, records, self.fingerprint, self.selection_hash)
        self.assertEqual(summary["expected_instances"], 90)
        self.assertEqual(summary["passed_instances"], 1)
        self.assertEqual(summary["status_counts"]["not_run"], 89)
        self.assertFalse(summary["all_90_ready"])
        self.assertEqual(sum(d["selected"] for d in summary["per_repository"].values()), 90)

    def test_all_90_ready_only_after_all_statuses_passed(self):
        reports = {iid: {"status": "passed", "instance_id": iid,
                         "repository": repository_from_id(iid), "base_commit": "a" * 40,
                         "invariants_ok": True, "synthetic_patch_comparison_ok": True}
                   for iid in self.selected}
        summary = dut._summarize(self.selected, reports, self.fingerprint, self.selection_hash)
        self.assertTrue(summary["all_90_ready"])
        self.assertEqual(summary["passed_instances"], 90)
        reports[self.selected[-1]]["status"] = "stale"
        summary = dut._summarize(self.selected, reports, self.fingerprint, self.selection_hash)
        self.assertFalse(summary["all_90_ready"])
        self.assertEqual(summary["passed_instances"], 89)
        self.assertEqual(summary["status_counts"]["stale"], 1)

    def test_execute_skips_live_pass_without_running_docker_tests(self):
        iid = self.selected[0]
        metadata = {j: (repository_from_id(j), "a" * 40) for j in self.selected}
        reports = {j: {"instance_id": j, "repository": repository_from_id(j),
                       "base_commit": "a" * 40, "status": "not_run"}
                   for j in self.selected}
        reports[iid]["status"] = "passed"
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(dut, "_record_statuses", return_value=reports), \
             patch.object(dut, "run_repository_preflight") as run:
            summary, exit_code = dut.execute(self.selected, metadata, [iid], report_dir=Path(temp),
                                             fingerprint=self.fingerprint,
                                             selection_hash=self.selection_hash)
            run.assert_not_called()
            self.assertEqual(exit_code, 0)
            self.assertEqual(summary["passed_instances"], 1)

    def test_execute_stores_per_instance_and_global_summary_without_models(self):
        iid = self.selected[0]
        repo = repository_from_id(iid)
        metadata = {j: (repository_from_id(j), "a" * 40) for j in self.selected}
        def fake_run(instance_id, repo, commit, *, pull):
            self.assertEqual(instance_id, iid)
            self.assertFalse(pull)
            return {
                "instance_id": iid, "repository": repo, "base_commit": commit,
                "image": image_name(iid), "image_id": "sha256:fake",
                "status": "passed", "stage": "completed", "reason": "",
                "invariants_ok": True, "synthetic_patch_comparison_ok": True,
                "preflight_policy_version": dut.REPO_PREFLIGHT_POLICY,
                "review_test_policy_version": dut.REVIEW_TEST_POLICY,
                "main_issue_used": False, "official_test_patch_used": False, "model_calls": 0,
            }
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(dut, "_record_statuses", return_value={
                 j: {"instance_id": j, "repository": repository_from_id(j), "base_commit": "a" * 40,
                     "status": "not_run"} for j in self.selected}), \
             patch.object(dut, "run_repository_preflight", side_effect=fake_run) as invoke:
            result, exit_code = dut.execute(self.selected, metadata, [iid], report_dir=Path(temp),
                                            fingerprint=self.fingerprint,
                                            selection_hash=self.selection_hash)
            invoke.assert_called_once()
            self.assertEqual(exit_code, 0)
            self.assertEqual(result["passed_instances"], 1)
            self.assertFalse(result["all_90_ready"])
            persisted = json.loads(dut.report_file(Path(temp), iid).read_text(encoding="utf-8"))
            self.assertEqual(persisted["instance_preflight_policy_version"], dut.POLICY_VERSION)
            self.assertEqual(json.loads((Path(temp) / "summary.json").read_text())["expected_instances"], 90)

    def test_image_audit_does_not_start_dataset_or_testdriver(self):
        iid = self.selected[0]
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(dut, "check_image", return_value=(image_name(iid), "sha256:ok")) as inspect, \
             patch.object(dut, "run_repository_preflight") as run:
            result = dut.image_audit([iid], report_dir=Path(temp))
            self.assertEqual(result["present_images"], 1)
            inspect.assert_called_once()
            run.assert_not_called()

    def test_list_mode_is_offline_and_does_not_modify_reports(self):
        with patch.object(dut, "load_public_metadata") as metadata, \
             patch.object(dut, "check_image") as docker, \
             patch.object(dut, "run_repository_preflight") as run:
            self.assertEqual(dut.main(["--list", "--max-instances", "1"]), 0)
            metadata.assert_not_called()
            docker.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
