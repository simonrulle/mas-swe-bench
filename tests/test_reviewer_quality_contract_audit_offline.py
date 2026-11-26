"""Deterministic contract checks, independent of model/Docker/SWE-bench issues."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.reviewer_quality_cases import CASES, CASE_BY_REPO, issue_for, verify_oracle
from benchmark.reviewer_quality_calibration import (
    DEFAULT_REPORT_DIR, POLICY_VERSION, implementation_fingerprint, main,
)
from benchmark.reviewer_quality_oracles import AUDIT_CHECKS, audit_reference


class ReviewerQualityContractAuditOffline(unittest.TestCase):
    def test_twelve_new_references_pass_independent_property_checks(self):
        self.assertEqual(len(CASES), 12)
        self.assertEqual(len(AUDIT_CHECKS), 12)
        self.assertEqual({case.function for case in CASES}, set(AUDIT_CHECKS))
        for case in CASES:
            with self.subTest(case=case.repo):
                verify_oracle(case)

    def test_astropy_old_reference_fails_on_floating_endpoint(self):
        def old(value):
            return value % 360
        with self.assertRaises(AssertionError):
            audit_reference('mas_quality_wrap_degrees', old)

    def test_django_old_reference_fails_inner_separators(self):
        def old(left, right):
            return '/' + left.strip('/') + '/' + right.strip('/')
        with self.assertRaises(AssertionError):
            audit_reference('mas_quality_join_route', old)

    def test_xarray_old_reference_fails_on_large_finite_sum(self):
        def old(values):
            usable = [v for v in values if v is not None]
            if not usable:
                raise ValueError('no values')
            return sum(usable) / len(usable)
        with self.assertRaises(AssertionError):
            audit_reference('mas_quality_mean_present', old)

    def test_sklearn_old_reference_fails_on_large_finite_range(self):
        def old(values):
            if not values:
                return []
            low, high = min(values), max(values)
            if low == high:
                return [0.0 for _ in values]
            return [(v - low) / (high - low) for v in values]
        with self.assertRaises(AssertionError):
            audit_reference('mas_quality_minmax_scale', old)

    def test_pylint_old_reference_fails_override_of_str_method(self):
        import keyword
        def old(value):
            return isinstance(value, str) and value.isidentifier() and not keyword.iskeyword(value)
        with self.assertRaises(AssertionError):
            audit_reference('mas_quality_is_identifier', old)

    def test_pylint_v15_reference_fails_spoofed_class(self):
        import keyword
        def old(value):
            if not isinstance(value, str):
                return False
            text = str.__str__(value)
            return str.isidentifier(text) and not keyword.iskeyword(text)
        with self.assertRaises(TypeError):
            audit_reference('mas_quality_is_identifier', old)

    def test_sklearn_v15_reference_fails_mixed_number_rounding(self):
        # Two genuine v15 reference gaps, not mistakes by the reviewer.
        case = CASE_BY_REPO['scikit-learn/scikit-learn']
        ns = {}
        exec(case.good_source, ns)
        fn = ns[case.function]
        self.assertEqual(fn([1e20, 10**20 + 1]), [0.0, 1.0])
        self.assertEqual(fn([-10**308, 10**308]), [0.0, 1.0])

    def test_pylint_v16_rejects_fake_class_and_accepts_real_str_subclass(self):
        case = CASE_BY_REPO['pylint-dev/pylint']
        ns = {}
        exec(case.good_source, ns)
        fn = ns[case.function]
        class FakeStr:
            @property
            def __class__(self):
                return str
        class GenuineStr(str):
            def isidentifier(self):
                return False
        self.assertTrue(isinstance(FakeStr(), str))
        self.assertIs(fn(FakeStr()), False)
        self.assertIs(fn(GenuineStr('valid_name')), True)
        self.assertIs(fn(GenuineStr('for')), False)

    def test_sklearn_v15_reference_has_unhandled_mixed_number_ranges(self):
        def old(values):
            import math
            if not values:
                return []
            low, high = min(values), max(values)
            if low == high:
                return [0.0 for _ in values]
            span = high - low
            if math.isinf(span):
                low_half, high_half = low / 2.0, high / 2.0
                half_span = high_half - low_half
                return [(value / 2.0 - low_half) / half_span for value in values]
            return [(value - low) / span for value in values]
        with self.assertRaises((ZeroDivisionError, OverflowError)):
            old([1e20, 10**20 + 1])
        with self.assertRaises(OverflowError):
            old([-10**308, 10**308])
        with self.assertRaises((AssertionError, ZeroDivisionError, OverflowError)):
            audit_reference('mas_quality_minmax_scale', old)

    def test_seaborn_reference_does_not_use_shadowable_module_set(self):
        case = CASE_BY_REPO['mwaskom/seaborn']
        # seaborn.__init__ defines its own public set function. Reflect that
        # global binding when executing this synthetic function locally.
        namespace = {'set': lambda *args: (_ for _ in ()).throw(
            AssertionError('seaborn.set is not builtins.set'))}
        exec(compile(case.good_source, '<synthetic-seaborn>', 'exec'), namespace)
        audit_reference(case.function, namespace[case.function])
        self.assertNotIn('dict.fromkeys', case.good_source)

    def test_all_synthetic_specs_explicitly_restrict_numeric_domain(self):
        for repo in ('astropy/astropy', 'pydata/xarray',
                     'scikit-learn/scikit-learn'):
            spec = CASE_BY_REPO[repo].specification
            self.assertIn('finite', spec)
        self.assertIn('str SUBCLASS', CASE_BY_REPO['pylint-dev/pylint'].specification)
        self.assertIn('INNER duplicate', CASE_BY_REPO['django/django'].specification)

    def test_oracle_not_disclosed_in_issue_or_analysis(self):
        for case in CASES:
            prompt_text = issue_for(case, case.import_candidates[0])
            self.assertNotIn(case.good_source.rstrip(), prompt_text)
            self.assertNotIn('AUDIT_CHECKS', prompt_text)
            self.assertIn('SYNTHETIC', prompt_text)

    def test_audit_only_does_not_touch_docker_or_models_and_writes_new_report(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('benchmark.reviewer_quality_calibration.load_preflight_anchor',
                   side_effect=AssertionError('preflight was invoked')):
            rc = main(['--audit-only', '--max-repos', '2', '--report-dir', tmp])
            self.assertEqual(rc, 0)
            data = json.loads((Path(tmp) / 'contract_audit.json').read_text())
            self.assertEqual(data['policy_version'], POLICY_VERSION)
            self.assertEqual(data['audited_repositories'], 2)
            self.assertTrue(all(r['known_faulty_rejected'] for r in data['results']))

    def test_v1_reports_preserved_and_oracle_in_fingerprint(self):
        self.assertEqual(DEFAULT_REPORT_DIR.name, 'reviewer_quality_calibration_v3')
        self.assertIn('v3-expanded-oracles', POLICY_VERSION)
        before = implementation_fingerprint()
        self.assertEqual(before, implementation_fingerprint())
        import inspect
        from benchmark import reviewer_quality_calibration
        self.assertIn('benchmark/reviewer_quality_oracles.py',
                      inspect.getsource(reviewer_quality_calibration.implementation_fingerprint))


if __name__ == '__main__':
    unittest.main()
