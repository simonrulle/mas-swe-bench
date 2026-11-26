"""Prüft das einheitliche globale 1-Mio-Tokenbudget ohne LLM oder Docker."""
from __future__ import annotations

import ast
from pathlib import Path
import unittest

from benchmark.metrics import TokenLimitExceeded, collect_metrics, record_tokens
from core.limits import DEFAULT_BENCHMARK_TOKEN_LIMIT, MAX_AGENT_INVOCATION_TOKENS


ROOT = Path(__file__).resolve().parents[1]


class GlobalTokenBudgetOffline(unittest.TestCase):
    def test_standard_budget_is_one_million(self):
        self.assertEqual(DEFAULT_BENCHMARK_TOKEN_LIMIT, 1_000_000)

    def test_runner_api_and_cli_use_same_default(self):
        """Parser ohne Import des LangGraph- und HuggingFace-Runners prüfen."""
        tree = ast.parse((ROOT / 'benchmark' / 'runner.py').read_text(encoding='utf-8'))
        runner = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == 'run_benchmark'
        )
        names = [arg.arg for arg in runner.args.kwonlyargs]
        default = runner.args.kw_defaults[names.index('max_total_tokens')]
        self.assertIsInstance(default, ast.Name)
        self.assertEqual(default.id, 'DEFAULT_BENCHMARK_TOKEN_LIMIT')

        cli_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'add_argument'
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == '--max-total-tokens'
        ]
        self.assertEqual(len(cli_calls), 1)
        default_cli = next(kw.value for kw in cli_calls[0].keywords if kw.arg == 'default')
        self.assertIsInstance(default_cli, ast.Name)
        self.assertEqual(default_cli.id, 'DEFAULT_BENCHMARK_TOKEN_LIMIT')

    def test_cumulative_budget_shared_across_all_roles(self):
        with collect_metrics(max_total_tokens=DEFAULT_BENCHMARK_TOKEN_LIMIT) as collector:
            record_tokens('analyst', 195_000, 5_000)
            record_tokens('coder', 380_000, 20_000)
            record_tokens('test_designer', 95_000, 5_000)
            record_tokens('reviewer', 265_000, 15_000)
            self.assertEqual(collector.total_tokens, 980_000)
            with self.assertRaises(TokenLimitExceeded) as ctx:
                record_tokens('supervisor', 22_000, 1_000)
            self.assertEqual(ctx.exception.limit, 1_000_000)
            self.assertEqual(collector.total_tokens, 1_003_000)
            self.assertEqual(collector.model_calls, 5)

    def test_invocation_soft_cap_remains_separate(self):
        self.assertEqual(MAX_AGENT_INVOCATION_TOKENS, 500_000)


if __name__ == '__main__':
    unittest.main()
