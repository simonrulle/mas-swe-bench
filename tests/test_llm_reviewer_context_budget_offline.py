"""Kontext-/Budgetschutz ohne Modell, LangChain oder Docker pruefen."""
import unittest

from core.context_window import bounded_tool_result, recent_round_messages
from core.limits import MAX_AGENT_INVOCATION_TOKENS, TOOL_RESULT_CHAR_LIMITS
from benchmark.metrics import (agent_invocation_token_soft_limit,
                               collect_metrics, current_agent_soft_token_limit,
                               record_tokens, record_tool)


class ContextBudgetOffline(unittest.TestCase):
    def test_last_three_complete_batches(self):
        batches = [[f"ai-{i}", f"tool-{i}"] for i in range(6)]
        self.assertEqual(recent_round_messages(batches, keep_rounds=3),
                         ['ai-3','tool-3','ai-4','tool-4','ai-5','tool-5'])

    def test_reject_zero_history(self):
        with self.assertRaises(ValueError):
            recent_round_messages([["x"]], keep_rounds=0)

    def test_short_output_is_unchanged(self):
        self.assertEqual(bounded_tool_result("read_file", "ok", TOOL_RESULT_CHAR_LIMITS), "ok")

    def test_tool_output_is_bounded_with_hint(self):
        result = bounded_tool_result("search_code", "x"*9000, TOOL_RESULT_CHAR_LIMITS)
        self.assertTrue(result.startswith("x"*2200))
        self.assertIn("GEKUERZT", result)
        self.assertLess(len(result), 2500)

    def test_full_run_agent_budget(self):
        self.assertEqual(agent_invocation_token_soft_limit(60000), 60000)
        self.assertEqual(agent_invocation_token_soft_limit(500000), MAX_AGENT_INVOCATION_TOKENS)
        with collect_metrics(max_total_tokens=60000):
            self.assertEqual(current_agent_soft_token_limit(), 60000)

    def test_audit_metrics_capture_per_call_usage(self):
        with collect_metrics(max_total_tokens=60000) as c:
            record_tokens("analyst", 700, 100)
            record_tokens("coder", 900, 150)
            record_tool("read_file", "hello")
        data = c.snapshot()
        self.assertEqual(len(data["model_call_usage"]), 2)
        self.assertEqual(data["model_call_usage"][1]["role"], "coder")
        self.assertEqual(data["tool_response_chars_by_name"]["read_file"], 5)


if __name__ == "__main__":
    unittest.main()
