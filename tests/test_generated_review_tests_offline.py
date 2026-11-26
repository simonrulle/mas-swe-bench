"""Offline-Tests des neuen Reviewer-/Testdienstes – kein Docker, keine API."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.review_test_runner import (
    TestCase, check_image, image_name, validate_cases, _test_driver,
    _read_results, compare_results, run_generated_tests, POLICY_VERSION,
)


def case(name="repro", category="reproduction", code="assert 1 == 2"):
    return TestCase(name, "konkrete Issue-Anforderung", category, code)


class TestDesignBoundariesOffline(unittest.TestCase):
    def test_image_name_uses_only_instance_id(self):
        self.assertEqual(image_name("astropy__astropy-7746"),
            "swebench/sweb.eval.x86_64.astropy_1776_astropy-7746:latest")

    def test_image_preflight_rejects_mismatched_base_commit(self):
        from core.review_test_runner import check_review_environment
        expected = 'a' * 40
        calls = []
        def fake_run(args, **kwargs):
            calls.append(args)
            if args[:2] == ['git', 'rev-parse']:
                return subprocess.CompletedProcess(args, 0, expected + '\n', '')
            return subprocess.CompletedProcess(args, 1, '', 'fatal: wrong base')
        with patch('core.review_test_runner.subprocess.run', side_effect=fake_run):
            compatible, reason = check_review_environment('/tmp', 'image:latest')
        self.assertFalse(compatible)
        self.assertIn('nicht kompatibel', reason)
        self.assertIn('merge-base', calls[1][-1])

    def test_image_preflight_accepts_valid_base_commit(self):
        from core.review_test_runner import check_review_environment
        expected = 'a' * 40
        with patch('core.review_test_runner.subprocess.run', side_effect=[
            subprocess.CompletedProcess([], 0, expected + '\n', ''),
            subprocess.CompletedProcess([], 0, '', ''),
        ]):
            compatible, _ = check_review_environment('/tmp', 'image:latest')
        self.assertTrue(compatible)

    def test_disallows_importing_repository_tests(self):
        good, bad = validate_cases([case(code='from astropy.wcs.tests import test_wcs\nassert True')])
        self.assertFalse(good)
        self.assertTrue(bad)

    def test_invalid_image_name_rejected(self):
        for value in ("../etc/passwd", "a;b__c-1", "missing", "a__b-1/anything"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                image_name(value)

    def test_image_missing_means_unavailable_not_passed(self):
        with patch('core.review_test_runner.subprocess.run', return_value=
                   subprocess.CompletedProcess([], 1, '', 'missing')):
            image, reason = check_image("astropy__astropy-7746")
        self.assertIsNone(image)
        self.assertIn('fehlt', reason)

    def test_validates_syntax_without_running_code(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / 'must-not-exist'
            code = f"from pathlib import Path; Path({str(marker)!r}).write_text('oops')"
            valid, bad = validate_cases([case(code=code)])
            self.assertFalse(valid)
            self.assertTrue(bad)
            self.assertFalse(marker.exists())

    def test_rejects_no_assertion(self):
        valid, bad = validate_cases([case(code="print('looks fine')")])
        self.assertFalse(valid)
        self.assertTrue(bad)

    def test_blocks_official_test_references(self):
        for code in (
            "import swebench\nassert True",
            "open('gold_patch', 'rb')\nassert True",
            "from astropy.tests import test_sample\nassert True",
        ):
            with self.subTest(code=code):
                good, bad = validate_cases([case(code=code)])
                self.assertFalse(good)
                self.assertTrue(bad)

    def test_rejects_invalid_code(self):
        good, bad = validate_cases([case(code="def broken(: pass")])
        self.assertFalse(good)
        self.assertTrue(bad)

    def test_rejects_oversized_code(self):
        good, bad = validate_cases([case(code="x" * 6001)])
        self.assertFalse(good)
        self.assertTrue(bad)

    def test_caps_number_of_tests(self):
        good, bad = validate_cases([case(str(i), code="assert True") for i in range(9)])
        self.assertEqual(len(good), 3)

    def test_invalid_category(self):
        good, bad = validate_cases([case(category="not-a-category")])
        self.assertFalse(good)
        self.assertTrue(bad)

    def test_runner_script_reports_each_case(self):
        selected = [case('pass', code='import math\nassert math.sqrt(4) == 2'),
                    case('fail', code='assert 1 == 3')]
        driver = _test_driver(selected)
        cp = subprocess.run([sys.executable, '-c', driver], text=True,
                            capture_output=True, check=False, timeout=10)
        self.assertEqual(cp.returncode, 0)
        results = _read_results(cp.stdout, 2)
        self.assertEqual([r['status'] for r in results], ['passed', 'failed'])

    def test_missing_result_marker_is_not_success(self):
        self.assertIsNone(_read_results('All tests passed\n', 2))

    def test_unimportable_environment_not_patch_failure(self):
        selected = [case(code='import definitely_nonexistent_dummy_module')]
        cp = subprocess.run([sys.executable, '-c', _test_driver(selected)],
                            text=True, capture_output=True, check=False, timeout=10)
        self.assertEqual(_read_results(cp.stdout, 1)[0]['status'], 'environment_error')


class BaselineComparisonOffline(unittest.TestCase):
    def _compare(self, category, before, after):
        return compare_results([case(category=category)],
                               [{'status': before, 'detail': 'before'}],
                               [{'status': after, 'detail': 'after'}])

    def test_reproduction_improved_only_fail_pass(self):
        out = self._compare('reproduction', 'failed', 'passed')
        self.assertEqual(out['status'], 'improvement_observed')

    def test_reproduction_fail_fail_is_unresolved(self):
        out = self._compare('reproduction', 'failed', 'failed')
        self.assertEqual(out['status'], 'reproduction_unresolved')

    def test_reproduction_pass_pass_does_not_prove_repair(self):
        out = self._compare('reproduction', 'passed', 'passed')
        self.assertEqual(out['status'], 'inconclusive')

    def test_baseline_pass_patch_fail_reproduction_is_also_regression(self):
        out = self._compare('reproduction', 'passed', 'failed')
        self.assertEqual(out['status'], 'regression_detected')

    def test_baseline_pass_patch_fail_is_regression(self):
        out = self._compare('invariant', 'passed', 'failed')
        self.assertEqual(out['status'], 'regression_detected')

    def test_baseline_fail_patch_fail_not_attributed_to_patch(self):
        out = self._compare('invariant', 'failed', 'failed')
        self.assertEqual(out['status'], 'inconclusive')

    def test_import_error_not_regression(self):
        out = self._compare('invariant', 'environment_error', 'failed')
        self.assertEqual(out['status'], 'inconclusive')

    def test_regression_priority_over_improvement(self):
        cases = [case('rep'), case('inv', category='invariant')]
        before = [{'status': 'failed'}, {'status': 'passed'}]
        after = [{'status': 'passed'}, {'status': 'failed'}]
        self.assertEqual(compare_results(cases, before, after)['status'], 'regression_detected')


class ExecutionPolicyOffline(unittest.TestCase):
    def test_invalid_plan_never_invokes_docker(self):
        with patch('core.review_test_runner._run_once') as execution:
            result = run_generated_tests('/tmp', 'x__y-1', [case(code='invalid !')])
        self.assertEqual(result['status'], 'unavailable')
        execution.assert_not_called()

    def test_missing_image_never_invokes_docker(self):
        with patch('core.review_test_runner.check_image', return_value=(None, 'missing')):
            with patch('core.review_test_runner._run_once') as execution:
                result = run_generated_tests('/tmp', 'x__y-1', [case()])
        self.assertEqual(result['status'], 'unavailable')
        execution.assert_not_called()

    def test_no_golden_tests_or_reference_patch(self):
        source = (Path(__file__).resolve().parents[1] / 'core/review_test_runner.py').read_text()
        self.assertNotIn('instance.test_patch', source)
        self.assertNotIn('instance.gold_patch', source)
        self.assertNotIn('instance.FAIL_TO_PASS', source)

    def test_two_comparable_runs_and_recorded_case_code(self):
        # Testet deterministische Reihenfolge und die wissenschaftliche
        # Reproduzierbarkeit ohne Docker zu starten.
        baseline = {'status': 'executed', 'raw_output': 'MAS_TEST_RESULT_V1:' +
                    json.dumps([{'name':'rep','status':'failed','detail':'wrong'}]), 'exit_code':0}
        patched = {'status': 'executed', 'raw_output': 'MAS_TEST_RESULT_V1:' +
                   json.dumps([{'name':'rep','status':'passed','detail':''}]), 'exit_code':0}
        with patch('core.review_test_runner.prepare_patch_workspace',
                   side_effect=lambda _repo, dir, apply_patch=False:
                   (Path(dir) / 'patch.diff', 'BASE' if not apply_patch else 'PATCH')):
            with patch('core.review_test_runner._run_once', side_effect=[baseline, patched]) as calls:
                result = run_generated_tests('/tmp', 'x__y-1', [case('rep')],
                                             prepared_image='fixed-image', image_id='sha256:abc')
        self.assertEqual(result['status'], 'improvement_observed')
        self.assertEqual([c.args[3] for c in calls.call_args_list], ['BASE', 'PATCH'])
        self.assertEqual(result['generated_tests'][0]['code'], 'assert 1 == 2')

    def test_image_failure_keeps_failed_test_unavailable(self):
        with patch('core.review_test_runner.prepare_patch_workspace',
                   side_effect=lambda _repo, dir, apply_patch=False: (Path(dir) / 'patch.diff', 'BASE')):
            with patch('core.review_test_runner._run_once',
                       return_value={'status':'unavailable', 'reason':'INFRA_TESTBED_WRONG_COMMIT'}):
                result = run_generated_tests('/tmp', 'x__y-1', [case()],
                                             prepared_image='fixed-image')
        self.assertEqual(result['status'], 'unavailable')
        self.assertIn('WRONG_COMMIT', result['reason'])

    def test_test_version_is_explicit(self):
        self.assertIn('baseline-patch', POLICY_VERSION)


if __name__ == '__main__':
    unittest.main()
