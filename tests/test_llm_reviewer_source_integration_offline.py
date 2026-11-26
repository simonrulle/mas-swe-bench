"""v8: LangChain-Reviewer mit Fake-LLM; prüft echte Prompt-/Ergebnisübergabe.

Keine OpenAI-API, keine Docker-Tests, keine SWE-bench-Bewertung.
Benötigt die normalen LangChain-Abhängigkeiten der Projekt-venv.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from benchmark.metrics import collect_metrics
from core.patch_validation import PatchValidation
from core.reviewer import reviewer_node


class CapturingLLM:
    def __init__(self, verdict="accept"):
        self.messages = []
        self.verdict = verdict

    def invoke(self, messages):
        self.messages.append(messages)
        parsed = SimpleNamespace(
            verdict=self.verdict,
            finding=("src/calc.py:3: Rückgabepfad verletzt die beschriebene Invariante."
                     if self.verdict == "revise" else "Keine belegbare Abweichung; Tests nicht ausgeführt."),
            instruction=("Behalte den bisherigen Rückgabepfad bei."
                         if self.verdict == "revise" else ""),
            issue_alignment="Issue-Geltungsbereich abgeglichen",
            analyst_constraints="WARNUNG_432 berücksichtigt",
            regression_risks="Rückgabepfad gesichtet",
            counterexample="Leere Liste gedanklich geprüft; nicht ausgeführt",
        )
        return {
            "raw": AIMessage(content="", usage_metadata={
                "input_tokens": 150, "output_tokens": 80, "total_tokens": 230,
            }),
            "parsed": parsed,
            "parsing_error": None,
        }


class FakeModel:
    def __init__(self, llm):
        self.llm = llm

    def with_structured_output(self, *_args, **_kwargs):
        return self.llm


class ReviewerSourceIntegrationOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "calc.py").write_text(
            "def transform(value):\n"
            "    if value is None:\n"
            "        return []\n"
            "    return [value]\n", encoding="utf-8"
        )
        self.state = {
            "repo_path": str(self.root),
            "issue_description": "Bearbeite den Sonderfall ohne Regressionen",
            "analysis_summary": "WARNUNG_432: Rückgabe src/calc.py:3 nicht entfernen.",
            "current_patch": (
                "diff --git a/src/calc.py b/src/calc.py\n"
                "@@ -3,1 +3,1 @@\n-        return None\n+        return []\n"
            ),
            "iteration_count": 1,
            "stagnant_patch_count": 0,
        }

    def _review(self, llm):
        with patch("core.reviewer.validate_current_patch", return_value=PatchValidation(True, "OK")):
            with patch("core.reviewer.make_model", return_value=FakeModel(llm)):
                with collect_metrics(max_total_tokens=500000) as collector:
                    answer = reviewer_node(self.state)
                    metrics = collector.snapshot()
        return answer, metrics

    def test_source_excerpts_and_analyst_warnings_reach_llm(self):
        llm = CapturingLLM()
        result, metrics = self._review(llm)
        prompt = str(llm.messages[0][1])
        self.assertIn("WARNUNG_432", prompt)
        self.assertIn("GEÄNDERTER CODE: src/calc.py", prompt)
        self.assertIn("return []", prompt)
        self.assertIn("PRODUKTIONSCODE", prompt)
        self.assertIn("Bearbeite den Sonderfall", prompt)
        self.assertEqual(result["review_status"], "accepted")
        self.assertEqual(result["review_checks"]["code_context_sources"], ["src/calc.py"])
        self.assertEqual(result["review_checks"]["analyst_constraints"], "WARNUNG_432 berücksichtigt")
        self.assertEqual(metrics["tokens_by_role"]["reviewer"]["model_calls"], 1)
        self.assertEqual(metrics["test_runs"], 0)

    def test_concrete_revision_produces_one_instruction(self):
        llm = CapturingLLM(verdict="revise")
        result, metrics = self._review(llm)
        self.assertEqual(result["review_status"], "needs_revision")
        self.assertIn("Konkrete Korrektur", result["review_feedback"])
        self.assertEqual(result["reviewed_iteration"], 1)
        self.assertEqual(metrics["test_runs"], 0)

    def test_large_diff_is_explicitly_marked_truncated(self):
        self.state["current_patch"] += "\n" + ("x" * 49000)
        llm = CapturingLLM()
        result, _ = self._review(llm)
        self.assertTrue(result["review_checks"]["patch_truncated"])
        self.assertIn("DIFF GEKÜRZT", str(llm.messages[0][1]))
        self.assertEqual(result["review_status"], "accepted")

    def test_nonexistent_file_does_not_crash_reviewer(self):
        self.state["current_patch"] = "diff --git a/src/missing.py b/src/missing.py\n@@ -1 +1 @@\n-x\n+y"
        self.state["analysis_summary"] = "Keine Datei mit Zeilennummer referenziert."
        llm = CapturingLLM()
        result, metrics = self._review(llm)
        self.assertEqual(result["review_status"], "accepted")
        self.assertEqual(result["review_checks"]["code_context_sources"], [])
        self.assertIn("Keine sicher lesbaren", str(llm.messages[0][1]))
        self.assertEqual(metrics["model_calls"], 1)


if __name__ == "__main__":
    unittest.main()
