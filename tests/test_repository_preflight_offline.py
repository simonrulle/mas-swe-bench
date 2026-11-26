"""Reine Offline-Tests für das 12-Repo-Preflight (keine LLMs/Docker)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.preflight_review_repositories import (
    POLICY_VERSION,
    _read_cached,
    _stage_result,
    import_name,
    prefer_existing_image,
    run_repository_preflight,
    select_one_per_repo,
    synthetic_patch_case,
)
from benchmark.test_preflight import DEFAULT_SELECTION, load_selection
from core.review_test_runner import validate_cases


class RepositoryPreflightOffline(unittest.TestCase):
    def test_selected_main_tasks_group_into_exactly_twelve_repos(self):
        selected = load_selection(DEFAULT_SELECTION)
        chosen = select_one_per_repo(selected)
        self.assertEqual(len(selected), 90)
        self.assertEqual(len(chosen), 12)
        self.assertEqual(chosen["astropy/astropy"], "astropy__astropy-12907")
        self.assertIn("scikit-learn/scikit-learn", chosen)
        self.assertIn("sympy/sympy", chosen)

    def test_prefer_existing_main_image_but_only_from_selection(self):
        selection = ["astropy__astropy-12907", "astropy__astropy-7746", "django__django-10914"]
        original = select_one_per_repo(selection)
        from core.review_test_runner import image_name
        preferred = prefer_existing_image(
            selection, original, {image_name("astropy__astropy-7746")}
        )
        self.assertEqual(preferred["astropy/astropy"], "astropy__astropy-7746")
        self.assertEqual(preferred["django/django"], "django__django-10914")

    def test_import_alias_handles_scikit_learn(self):
        self.assertEqual(import_name("scikit-learn/scikit-learn"), "sklearn")
        self.assertEqual(import_name("mwaskom/seaborn"), "seaborn")
        self.assertEqual(import_name("pallets/flask"), "flask")

    def test_synthetic_case_has_required_assert_and_no_benchmark_data(self):
        c = synthetic_patch_case("mas_preflight_probe_123.py", "VALUE = 42\n")
        valid, invalid = validate_cases([c])
        self.assertEqual(len(valid), 1)
        self.assertFalse(invalid)
        self.assertEqual(c.category, "reproduction")
        self.assertNotIn("test_patch", c.code)

    def test_missing_image_does_not_launch_model_or_docker_tests(self):
        with patch("benchmark.preflight_review_repositories.check_image", return_value=(None, "not found")), \
             patch("benchmark.preflight_review_repositories.ensure_repository_cached") as cached, \
             patch("benchmark.preflight_review_repositories.run_generated_tests") as tested:
            result = run_repository_preflight("astropy__astropy-12907", "astropy/astropy", "a"*40)
        self.assertEqual(result["status"], "missing_image")
        self.assertEqual(result["model_calls"], 0)
        cached.assert_not_called()
        tested.assert_not_called()

    def test_synthetic_worktree_patch_is_detected_and_discarded(self):
        import subprocess
        from benchmark.repository import get_head_commit
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            def git(*argv):
                return subprocess.run(["git", *argv], cwd=repo, capture_output=True, text=True, check=True)
            git("init", "-q")
            git("config", "user.email", "test@example.org")
            git("config", "user.name", "Test")
            (repo / "README.md").write_text("baseline\n", encoding="utf-8")
            git("add", "README.md")
            git("commit", "-qm", "baseline")
            sha = get_head_commit(repo)
            def simulate_tests(worktree, instance_id, cases, **kwargs):
                diff = subprocess.run(["git", "diff", "HEAD", "--"], cwd=worktree,
                                      capture_output=True, text=True, check=True).stdout
                self.assertIn("new file mode", diff)
                self.assertIn("mas_preflight_probe_", diff)
                self.assertEqual(len(cases), 3)
                return {"status": "improvement_observed", "evidence_level": "reproduction_improved", "cases": [
                    {"name": cases[0].name, "category": "invariant", "comparison": "preserved", "baseline": "passed", "candidate": "passed"},
                    {"name": cases[1].name, "category": "invariant", "comparison": "preserved", "baseline": "passed", "candidate": "passed"},
                    {"name": cases[2].name, "category": "reproduction", "comparison": "improved", "baseline": "failed", "candidate": "passed"},
                ]}
            with patch("benchmark.preflight_review_repositories.check_image", return_value=("test-image", "sha256:fake")), \
                 patch("benchmark.preflight_review_repositories._cache_repo", return_value=repo), \
                 patch("benchmark.preflight_review_repositories.check_review_environment", return_value=(True, "ok")), \
                 patch("benchmark.preflight_review_repositories.run_generated_tests", side_effect=simulate_tests) as mocked:
                result = run_repository_preflight("astropy__astropy-12907", "astropy/astropy", sha)
            self.assertEqual(result["status"], "passed", result)
            self.assertTrue(result["synthetic_patch_comparison_ok"])
            self.assertTrue(result["invariants_ok"])
            mocked.assert_called_once()
            self.assertEqual(git("status", "--porcelain").stdout.strip(), "")
            self.assertFalse(list(repo.glob("mas_preflight_probe_*.py")))

    def test_incompatible_environment_prevents_generated_tests(self):
        with patch("benchmark.preflight_review_repositories.check_image", return_value=("image", "sha256:x")), \
             patch("benchmark.preflight_review_repositories._cache_repo") as cache, \
             patch("benchmark.preflight_review_repositories.isolated_worktree") as worktree, \
             patch("benchmark.preflight_review_repositories.check_review_environment", return_value=(False, "bad commit")), \
             patch("benchmark.preflight_review_repositories.run_generated_tests") as generated:
            cache.return_value = Path("/tmp/example")
            worktree.return_value.__enter__.return_value = (Path("/tmp/example"), "x")
            with patch("benchmark.preflight_review_repositories.verify_base_commit", return_value="a"*40):
                result = run_repository_preflight("astropy__astropy-12907", "astropy/astropy", "a"*40)
        self.assertEqual(result["status"], "environment_unavailable")
        generated.assert_not_called()

    def test_cached_success_must_match_policy_and_instance(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "x.json"
            obj = _stage_result("foo__foo-42", "foo/foo")
            obj["status"] = "passed"
            obj["review_test_policy_version"] = "x"
            p.write_text(json.dumps(obj))
            self.assertIsNone(_read_cached(p, "foo__foo-42"))
            obj["review_test_policy_version"] = __import__("core.review_test_runner", fromlist=["POLICY_VERSION"]).POLICY_VERSION
            p.write_text(json.dumps(obj))
            self.assertEqual(_read_cached(p, "foo__foo-42")["preflight_policy_version"], POLICY_VERSION)
            self.assertIsNone(_read_cached(p, "foo__foo-44"))


if __name__ == "__main__":
    unittest.main()
