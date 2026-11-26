"""v13: echte Datei-/CLI-Reproduktionen, stabiles Testdesign, priorisierter Abbruch.

Reine Offline-Tests: kein Docker, kein LLM, kein Netzwerk.
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from core.review_test_runner import (
    TestCase, validate_cases, _test_driver, _read_results, _run_once,
    CASE_TIMEOUT_SECONDS,
)
from core.test_plan_cache import (
    serialize_plan, deserialize_plan, PLAN_CACHE_POLICY_VERSION,
)
from benchmark.termination_policy import resolve_termination_reason


def case(name: str, code: str, category: str = "reproduction") -> TestCase:
    return TestCase(name=name, requirement="Issue-Reproduktion", category=category, code=code)


class SandboxPermissionsOffline(unittest.TestCase):
    def test_filesystem_operations_and_subprocess_allowed_in_test_code(self):
        code = (
            'import os, subprocess, sys, tempfile\n'
            'from pathlib import Path\n'
            'with tempfile.TemporaryDirectory() as d:\n'
            '    f = Path(d) / "example.sql"\n'
            '    f.write_bytes(b"SQL")\n'
            '    assert f.read_bytes() == b"SQL"\n'
            '    assert subprocess.run([sys.executable, "-c", "pass"], check=False).returncode == 0\n'
        )
        good, bad = validate_cases([case('filesystem', code)])
        self.assertEqual(len(good), 1, bad)

    def test_container_driver_executes_scratch_file_and_cli(self):
        script = _test_driver([case('io', '''import os, sys, subprocess
from pathlib import Path
p = Path(os.environ["MAS_REVIEW_SCRATCH"]) / "out.txt"
p.write_text("content", encoding="utf-8")
assert p.read_text(encoding="utf-8") == "content"
result = subprocess.run([sys.executable, "-c", "print(42)"], capture_output=True, text=True)
assert result.stdout.strip() == "42"
''')])
        cp = subprocess.run([sys.executable, '-c', script], capture_output=True,
                            text=True, check=False, timeout=20)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(_read_results(cp.stdout, 1)[0]['status'], 'passed')

    def test_each_case_is_its_own_process(self):
        tests = [case('changes-cwd', '''import os
os.chdir(os.environ["MAS_REVIEW_SCRATCH"])
assert os.getcwd() == os.environ["MAS_REVIEW_SCRATCH"]
'''), case('retains-cwd', '''import os
assert os.getcwd() != os.environ["MAS_REVIEW_SCRATCH"]
''')]
        cp = subprocess.run([sys.executable, '-c', _test_driver(tests)],
                            capture_output=True, text=True, check=False, timeout=20)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual([x['status'] for x in _read_results(cp.stdout, 2)],
                         ['passed', 'passed'])

    def test_official_test_data_imports_still_rejected(self):
        examples = ['import swebench\nassert True',
                    'from astropy.wcs.tests import test_wcs\nassert True',
                    'open("gold_patch", "rb")\nassert True']
        for script in examples:
            with self.subTest(script=script):
                good, invalid = validate_cases([case('invalid', script)])
                self.assertFalse(good)
                self.assertTrue(invalid)

    def test_docker_isolation_flags_and_mounts(self):
        cp = subprocess.CompletedProcess([], 0, 'MAS_TEST_RESULT_V1:[]\n', '')
        with patch('core.review_test_runner.subprocess.run', return_value=cp) as call:
            _run_once('my-image', Path('/tmp/script.py'), Path('/tmp/patch'), 'set -eu\n')
        args = call.call_args.args[0]
        self.assertEqual(args[:2], ['docker', 'run'])
        for flag, value in [('--network', 'none'), ('--cap-drop', 'ALL'),
                            ('--security-opt', 'no-new-privileges'),
                            ('--pids-limit', '256'), ('--memory', '4g')]:
            self.assertIn(flag, args)
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn('--tmpfs', args)
        self.assertIn('size=128m', args[args.index('--tmpfs') + 1])
        mounts = [args[i+1] for i,x in enumerate(args) if x == '--mount']
        self.assertEqual(len(mounts), 2)
        self.assertTrue(all('readonly' in x for x in mounts))
        self.assertFalse(any('/var/run/docker.sock' in x for x in mounts))


class CachedTestPlanOffline(unittest.TestCase):
    def test_identical_plan_reused_over_patch_revisions(self):
        plan = {'status': 'planned', 'rationale': 'Anforderung',
                'cases': [case('reproduction', 'assert 1 == 2')],
                'invalid_cases': []}
        saved = serialize_plan(plan, 'issue 42', 'analyst v1')
        restored = deserialize_plan(saved, 'issue 42')
        self.assertEqual(saved['policy_version'], PLAN_CACHE_POLICY_VERSION)
        self.assertTrue(restored['cached'])
        self.assertEqual(restored['cases'], plan['cases'])
        self.assertEqual(restored['rationale'], 'Anforderung')

    def test_other_issue_and_tampering_force_new_plan(self):
        cache = serialize_plan({'status': 'planned', 'cases': [case('x','assert True')]}, 'one', 'a')
        self.assertIsNone(deserialize_plan(cache, 'two'))
        cache['cases'][0]['code'] = 'not valid python $$$'
        self.assertIsNone(deserialize_plan(cache, 'one'))

    def test_invalid_plan_does_not_get_retried(self):
        saved = serialize_plan({'status': 'invalid_plan', 'reason': 'No valid tests'}, 'issue', 'report')
        restored = deserialize_plan(saved, 'issue')
        self.assertEqual(restored['status'], 'invalid_plan')
        self.assertTrue(restored['cached'])


class TerminationPriorityOffline(unittest.TestCase):
    def test_token_limit_cannot_be_overwritten_by_stale_accepted_review(self):
        state = {'termination_reason': 'review_accepted', 'review_status': 'accepted'}
        self.assertEqual(resolve_termination_reason('aborted', 'token_limit_reached',
                                                   state, 'supervisor', 5), 'token_limit_reached')

    def test_completed_run_can_use_review_result(self):
        self.assertEqual(resolve_termination_reason('completed', None,
                                                   {'termination_reason': 'review_accepted'},
                                                   'supervisor', 5), 'review_accepted')

    def test_exception_or_interrupt_keeps_original_reason(self):
        for status, reason in [('error', 'graph_error'), ('aborted', 'user_interrupt')]:
            self.assertEqual(resolve_termination_reason(status, reason,
                             {'termination_reason': 'review_accepted'}, 'supervisor', 5), reason)


if __name__ == '__main__':
    unittest.main()
