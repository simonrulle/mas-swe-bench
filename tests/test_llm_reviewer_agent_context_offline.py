"""Echte run_agent-Logik mit simulierten Nachrichten und Tools, keine API-Aufrufe."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from benchmark.metrics import collect_metrics
from core.agents import run_agent


class FakeTool:
    def __init__(self, name, output="x" * 9000):
        self.name = name
        self.output = output

    def invoke(self, _args):
        return self.output


class FakeModel:
    def __init__(self, tool_rounds=4, per_round_tokens=1000):
        self.tool_rounds = tool_rounds
        self.per_round_tokens = per_round_tokens
        self.bound_calls = 0
        self.final_calls = 0
        self.observed_conversations = []

    def bind_tools(self, _tools):
        class Bound:
            def __init__(self, parent):
                self.parent = parent

            def invoke(self, messages):
                parent = self.parent
                parent.observed_conversations.append(messages)
                parent.bound_calls += 1
                if parent.bound_calls > parent.tool_rounds:
                    return AIMessage(content="Finale Analyse", usage_metadata={
                        "input_tokens": parent.per_round_tokens, "output_tokens": 10,
                        "total_tokens": parent.per_round_tokens + 10})
                n = parent.bound_calls
                return AIMessage(content="", tool_calls=[{
                    "id": f"call-{n}", "name": "search_code", "args": {"query": f"query-{n}"},
                }], usage_metadata={"input_tokens": parent.per_round_tokens,
                                    "output_tokens": 10,
                                    "total_tokens": parent.per_round_tokens + 10})
        return Bound(self)

    def invoke(self, messages):
        self.observed_conversations.append(messages)
        self.final_calls += 1
        return AIMessage(content="Abschluss ohne Tools", usage_metadata={
            "input_tokens": self.per_round_tokens, "output_tokens": 10,
            "total_tokens": self.per_round_tokens + 10})


class AgentContextOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = {"repo_path": str(Path(self.tmp.name)), "issue_description": "Fix foo",
                      "messages": [], "iteration_count": 0, "current_patch": ""}

    def test_history_is_bounded_but_audit_is_complete(self):
        model = FakeModel(tool_rounds=4, per_round_tokens=1000)
        with patch("core.agents._tools_for_role", return_value=[FakeTool("search_code")]):
            with collect_metrics(max_total_tokens=60000):
                update = run_agent(self.state, "analyst", model=model)
        # Modellrunde 5 enthält ausschließlich die letzten 3 vollständigen Tool-Runden.
        self.assertEqual(len(model.observed_conversations[-1]), 2 + 3 * 2)
        # Im State-Protokoll bleiben auch die zuvor ausgeblendeten Toolaufrufe enthalten.
        self.assertEqual(len(update["messages"]), 1 + 4 * 2 + 1)

    def test_soft_limit_finishes_without_more_tools(self):
        model = FakeModel(tool_rounds=30, per_round_tokens=1510)
        with patch("core.agents._tools_for_role", return_value=[FakeTool("search_code")]):
            with collect_metrics(max_total_tokens=20000) as c:
                update = run_agent(self.state, "analyst", model=model)
        self.assertEqual(model.final_calls, 1)
        self.assertLessEqual(model.bound_calls, 13)
        self.assertIn("Abschluss ohne Tools", str(update["messages"][-1].content))
        self.assertLess(c.total_tokens, 20000)

    def test_full_patch_is_not_truncated_when_exported(self):
        model = FakeModel(tool_rounds=0, per_round_tokens=1000)
        full_patch = "diff --git a/foo.py b/foo.py\n" + "z" * 20000
        with patch("core.agents._tools_for_role", return_value=[FakeTool("get_git_diff", full_patch)]):
            with collect_metrics(max_total_tokens=60000):
                update = run_agent(self.state, "coder", model=model)
        self.assertEqual(update["current_patch"], full_patch)


if __name__ == "__main__":
    unittest.main()
