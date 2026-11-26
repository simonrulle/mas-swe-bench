"""v7: Analysen werden an Coder und Reviewer übergeben (ohne API/Docker).

Diese Tests prüfen die Verdrahtung, nicht die inhaltliche Zuverlässigkeit eines LLM.
Benötigt die regulären LangChain-Abhängigkeiten der Projekt-venv.
"""
from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from benchmark.metrics import collect_metrics
from core.agents import run_agent
from core.patch_validation import PatchValidation
from core.reviewer import reviewer_node


class FakeLLM:
    def __init__(self, answer="Analysefazit: gezielte Änderung; Nachbarpfad beibehalten"):
        self.answer = answer
        self.messages = []

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        self.messages.append(messages)
        return AIMessage(content=self.answer, usage_metadata={
            "input_tokens": 60, "output_tokens": 12, "total_tokens": 72
        })


class FakeGitDiffTool:
    name = "get_git_diff"

    def invoke(self, _args):
        return "diff --git a/foo.py b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"


class CapturingReviewer:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return {
            "raw": AIMessage(content="", usage_metadata={
                "input_tokens": 70, "output_tokens": 11, "total_tokens": 81
            }),
            "parsed": SimpleNamespace(verdict="accept", finding="Nicht getestet", instruction=""),
        }


class FakeStructured:
    def __init__(self, reviewer):
        self.reviewer = reviewer

    def with_structured_output(self, *_args, **_kwargs):
        return self.reviewer


class EvidenceTransferOffline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = {
            "repo_path": self.temp.name,
            "issue_description": "Behebe foo, ohne die Nachbarfunktion zu ändern",
            "messages": [],
            "iteration_count": 0,
        }

    def test_analyst_persists_final_analysis_in_explicit_state_field(self):
        model = FakeLLM(answer="RISIKO_TEST: Bestehenden Sonderfall in foo.py erhalten.")
        with patch("core.agents._tools_for_role", return_value=[]):
            with collect_metrics(max_total_tokens=60000):
                result = run_agent(self.state, "analyst", model=model)
        self.assertIn("RISIKO_TEST", result["analysis_summary"])

    def test_coder_receives_saved_analysis_instead_of_last_other_role_message(self):
        model = FakeLLM(answer="Implementierung")
        self.state.update({
            "analysis_summary": "RISIKO_TEST: Nachbarpfad unverändert lassen.",
            "messages": [AIMessage(content="IRREFUEHRENDER_REVIEW_KONTEXT")],
        })
        with patch("core.agents._tools_for_role", return_value=[FakeGitDiffTool()]):
            with collect_metrics(max_total_tokens=60000):
                result = run_agent(self.state, "coder", model=model)
        prompt = str(model.messages[0][1].content)
        self.assertIn("RISIKO_TEST", prompt)
        self.assertNotIn("IRREFUEHRENDER_REVIEW_KONTEXT", prompt)
        self.assertIn("diff --git", result["current_patch"])

    def test_reviewer_receives_issue_analysis_and_actual_patch(self):
        self.state.update({
            "analysis_summary": "RISIKO_TEST: Nachbarpfad nicht global deaktivieren.",
            "current_patch": "diff --git a/foo.py b/foo.py\n+change",
            "iteration_count": 1,
            "stagnant_patch_count": 0,
        })
        capturing = CapturingReviewer()
        with patch("core.reviewer.validate_current_patch", return_value=PatchValidation(True, "OK")):
            with patch("core.reviewer.make_model", return_value=FakeStructured(capturing)):
                with collect_metrics(max_total_tokens=60000):
                    result = reviewer_node(self.state)
        prompt = str(capturing.messages[1][1])
        # LangChain-Konversation enthält (system, human); human ist Tupel.
        self.assertIn("RISIKO_TEST", prompt)
        self.assertIn("diff --git", prompt)
        self.assertIn("Behebe foo", prompt)
        self.assertEqual(result["review_status"], "accepted")


if __name__ == "__main__":
    unittest.main()
