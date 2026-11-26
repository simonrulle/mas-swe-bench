"""Keine Docker- oder LLM-Aufrufe: deterministische Qualität der Kalibrierung."""
from __future__ import annotations

import json
import subprocess
import tempfile
import types
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.reviewer_quality_cases import (
    CASES, CASE_BY_REPO, issue_for, analysis_for, verify_oracle,
)
from benchmark.reviewer_quality_calibration import (
    POLICY_VERSION, create_variant, discrimination, implementation_fingerprint,
    load_preflight_anchor, main, result_is_current, select_package_source,
    summarize, check_synthetic_import, evaluate_repository,
)
from benchmark.test_preflight import DEFAULT_SELECTION, load_selection
from benchmark.preflight_review_repositories import select_one_per_repo
from core.review_test_runner import image_name


class ReviewerQualityCalibrationOffline(unittest.TestCase):
    def test_exactly_twelve_unique_repos_from_main_selection(self):
        chosen = select_one_per_repo(load_selection(DEFAULT_SELECTION))
        self.assertEqual(len(chosen), 12)
        self.assertEqual(set(CASE_BY_REPO), set(chosen))
        self.assertEqual(len(CASES), 12)

    def test_all_good_oracles_pass_and_all_faulty_fail(self):
        for case in CASES:
            with self.subTest(repo=case.repo):
                verify_oracle(case)

    def test_synthetic_issue_contains_no_gold_or_main_issue_data(self):
        for case in CASES:
            issue = issue_for(case, case.import_candidates[0])
            self.assertIn(case.function, issue)
            self.assertIn('SYNTHETIC', issue)
            self.assertNotIn(case.good_source.strip(), issue)
            self.assertNotIn('FAIL_TO_PASS', issue)
            self.assertNotIn('test_patch', issue)
            self.assertIn('SYNTHETIC', analysis_for(case, case.import_candidates[0]))

    def _repo(self, directory: Path) -> Path:
        root = directory / 'repo'
        root.mkdir()
        def git(*argv):
            return subprocess.run(['git', *argv], cwd=root, check=True,
                                  capture_output=True, text=True)
        git('init', '-q')
        git('config', 'user.email', 'test@example.invalid')
        git('config', 'user.name', 'Test User')
        (root / 'src' / 'astropy').mkdir(parents=True)
        (root / 'src' / 'astropy' / '__init__.py').write_text('VALUE = 41\n')
        (root / 'tests' / 'astropy').mkdir(parents=True)
        (root / 'tests' / 'astropy' / '__init__.py').write_text('VALUE = 0\n')
        git('add', '.')
        git('commit', '-qm', 'baseline')
        return root

    def test_synthetic_variant_modifies_only_tracked_production_file(self):
        case = CASE_BY_REPO['astropy/astropy']
        with tempfile.TemporaryDirectory() as temp:
            root = self._repo(Path(temp))
            module, relative = select_package_source(root, case)
            self.assertEqual((module, relative), ('astropy', 'src/astropy/__init__.py'))
            original = (root / relative).read_bytes()
            patch_text = create_variant(root, relative, case.good_source)
            self.assertIn('mas_quality_wrap_degrees', patch_text)
            self.assertIn('src/astropy/__init__.py', patch_text)
            self.assertNotIn('tests/astropy', patch_text)
            cp = subprocess.run(['git', 'show', 'HEAD:' + relative], cwd=root,
                                capture_output=True, check=True)
            self.assertEqual(cp.stdout, original)
            self.assertEqual((root / 'tests' / 'astropy' / '__init__.py').read_text(), 'VALUE = 0\n')

    def test_anchor_requires_success_and_exact_image(self):
        iid = 'astropy__astropy-12907'
        data = {'status': 'passed', 'repository': 'astropy/astropy',
                'instance_id': iid, 'base_commit': 'b' * 40,
                'image': image_name(iid), 'image_id': 'sha256:' + '9' * 64}
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'astropy__astropy.json'
            p.write_text(json.dumps(data))
            anchor = load_preflight_anchor('astropy/astropy', Path(temp), {iid})
            self.assertEqual(anchor['base_commit'], 'b' * 40)
            data['status'] = 'failed'
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_preflight_anchor('astropy/astropy', Path(temp), {iid})
            data['status'] = 'passed'
            data['image'] = 'some-other-tag'
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_preflight_anchor('astropy/astropy', Path(temp), {iid})

    def test_smoke_only_never_invokes_llm_and_leaves_repo_clean(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = self._repo(Path(temp))
            base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo,
                                  text=True, capture_output=True, check=True).stdout.strip()
            evidence = {'status': 'improvement_observed', 'cases': [
                {'baseline': 'failed', 'candidate': 'passed', 'comparison': 'improved'}]}
            with patch('benchmark.reviewer_quality_calibration.check_image',
                       return_value=('synthetic-image', 'sha256:fake')), \
                 patch('benchmark.reviewer_quality_calibration._cache_repo', return_value=repo), \
                 patch('benchmark.reviewer_quality_calibration.check_review_environment',
                       return_value=(True, 'ok')), \
                 patch('benchmark.reviewer_quality_calibration.run_generated_tests',
                       return_value=evidence):
                result = evaluate_repository('astropy/astropy',
                    {'instance_id': 'astropy__astropy-12907', 'base_commit': base,
                     'image_id': 'sha256:fake'}, smoke_only=True)
            self.assertEqual(result['status'], 'smoke_passed')
            self.assertTrue(result['synthetic_import_smoke']['passed'])
            self.assertEqual(subprocess.run(['git', 'status', '--porcelain'], cwd=repo,
                              text=True, capture_output=True, check=True).stdout.strip(), '')

    def test_test_discrimination_requires_same_reproduction_case(self):
        good = {'test_comparisons': [{'name': 'R', 'category': 'reproduction',
                                     'baseline': 'failed', 'candidate': 'passed'}]}
        bad = {'test_comparisons': [{'name': 'R', 'category': 'reproduction',
                                    'baseline': 'failed', 'candidate': 'failed'}]}
        self.assertTrue(discrimination(good, bad)['discriminates'])
        bad['test_comparisons'][0]['candidate'] = 'passed'
        self.assertFalse(discrimination(good, bad)['discriminates'])
        bad['test_comparisons'][0]['category'] = 'invariant'
        self.assertFalse(discrimination(good, bad)['discriminates'])

    def test_two_reviewed_variants_share_one_independent_test_plan(self):
        from core.review_test_runner import TestCase
        with tempfile.TemporaryDirectory() as temp:
            repo = self._repo(Path(temp))
            base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo,
                                  text=True, capture_output=True, check=True).stdout.strip()
            plans = []
            reviewer_calls = []
            test_case = TestCase(name='boundary', category='reproduction',
                                 requirement='negative angles wrap',
                                 code='assert 1 + 1 == 2')
            planner = types.ModuleType('core.review_test_planner')
            planner.TEST_DESIGN_PROMPT = 'fake synthetic plan prompt'
            def fake_design(issue, analysis, source):
                plans.append(issue)
                self.assertIn('UNMODIFIED BASELINE SOURCE', source)
                self.assertNotIn('return max(0, value)', source)
                return {'status': 'planned', 'rationale': 'a boundary probe',
                        'cases': [test_case], 'invalid_cases': []}
            planner.design_tests = fake_design
            reviewer = types.ModuleType('core.reviewer')
            reviewer.REVIEWER_PROMPT = 'fake review prompt'
            def fake_review(state):
                reviewer_calls.append(state)
                self.assertEqual(len(state['review_test_plan']['cases']), 1)
                bad = 'max(0, value)' in state['current_patch']
                return {'review_status': 'needs_revision' if bad else 'accepted',
                        'patch_applicable': True, 'review_checks': {'test_plan_cache_status': 'reused'},
                        'review_feedback': 'mock', 'test_status': 'reproduction_unresolved' if bad else 'improvement_observed',
                        'review_test_evidence': {'cases': [{
                            'name': 'boundary', 'category': 'reproduction',
                            'baseline': 'failed',
                            'candidate': 'failed' if bad else 'passed',
                            'comparison': 'unresolved' if bad else 'improved',
                        }]}}
            reviewer.reviewer_node = fake_review
            with patch.dict(sys.modules, {'core.review_test_planner': planner, 'core.reviewer': reviewer}), \
                 patch('benchmark.reviewer_quality_calibration.check_image',
                       return_value=('synthetic-image', 'sha256:fake')), \
                 patch('benchmark.reviewer_quality_calibration._cache_repo', return_value=repo), \
                 patch('benchmark.reviewer_quality_calibration.check_review_environment',
                       return_value=(True, 'ok')), \
                 patch('benchmark.reviewer_quality_calibration.check_synthetic_import',
                       return_value={'passed': True}):
                result = evaluate_repository('astropy/astropy',
                    {'instance_id': 'astropy__astropy-12907', 'base_commit': base,
                     'image_id': 'sha256:fake'})
            self.assertEqual(result['status'], 'completed', result.get('reason'))
            self.assertEqual(len(plans), 1)
            self.assertEqual(len(reviewer_calls), 2)
            self.assertTrue(result['same_test_plan_reused'])
            self.assertEqual(result['correct_review_decisions'], 2)
            self.assertTrue(result['discrimination']['discriminates'])
            self.assertEqual(subprocess.run(['git', 'status', '--porcelain'], cwd=repo,
                              text=True, capture_output=True, check=True).stdout.strip(), '')

    def test_smoke_requires_failed_baseline_and_passed_candidate(self):
        evidence = {'status': 'improvement_observed', 'cases': [
            {'name': 'Synthetic helper visible in patched Python package',
             'baseline': 'failed', 'candidate': 'passed', 'comparison': 'improved'}]}
        with patch('benchmark.reviewer_quality_calibration.run_generated_tests', return_value=evidence) as run:
            result = check_synthetic_import(Path('/tmp/not-used'), 'astropy__astropy-12907',
                                            'astropy', 'mas_quality_wrap_degrees', 'image', 'sha256:fake')
        self.assertTrue(result['passed'])
        self.assertIn('hasattr(astropy', run.call_args.args[2][0].code)
        evidence['cases'][0]['baseline'] = 'passed'
        with patch('benchmark.reviewer_quality_calibration.run_generated_tests', return_value=evidence):
            result = check_synthetic_import(Path('/tmp/not-used'), 'astropy__astropy-12907',
                                            'astropy', 'mas_quality_wrap_degrees', 'image', 'sha256:fake')
        self.assertFalse(result['passed'])

    def test_resume_requires_same_implementation_and_image(self):
        anchor = {'instance_id': 'astropy__astropy-12907',
                  'base_commit': 'a' * 40, 'image_id': 'sha256:xyz'}
        report = {'policy_version': POLICY_VERSION, 'repository': 'astropy/astropy',
                  **anchor, 'implementation_sha256': implementation_fingerprint(),
                  'status': 'completed', 'known_good': {}, 'known_faulty': {}}
        self.assertTrue(result_is_current(report, 'astropy/astropy', anchor))
        report['implementation_sha256'] = 'stale'
        self.assertFalse(result_is_current(report, 'astropy/astropy', anchor))

    def test_summary_never_counts_missing_or_incomplete_reviews_as_correct(self):
        reports = [{'status': 'completed', 'repository': 'astropy/astropy',
                    'known_good': {'verdict_correct': True},
                    'known_faulty': {'verdict_correct': False},
                    'discrimination': {'discriminates': True}},
                   {'status': 'error', 'repository': 'django/django'}]
        s = summarize(reports, 2)
        self.assertEqual(s['completed_repositories'], 1)
        self.assertEqual(s['completed_assessments'], 2)
        self.assertEqual(s['correct_review_decisions'], 1)
        self.assertEqual(s['intended_assessments'], 4)

    def test_list_mode_requires_neither_preflight_nor_models(self):
        with patch('benchmark.reviewer_quality_calibration.evaluate_repository') as evaluator:
            rc = main(['--list', '--max-repos', '1'])
        self.assertEqual(rc, 0)
        evaluator.assert_not_called()


if __name__ == '__main__':
    unittest.main()
