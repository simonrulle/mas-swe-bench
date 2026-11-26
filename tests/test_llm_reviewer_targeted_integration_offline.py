"""v9: echter Reviewer-Node mit Fake-LLM, keine API-/Docker-Aufrufe."""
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


def answer(verdict, *, requests=None, checks=None, finding=None, instruction=""):
    return SimpleNamespace(
        verdict=verdict,
        finding=finding or ("src/calc.py:3 Rückgabepfad wurde verändert." if verdict == "revise"
                           else "Keine konkrete Abweichung nachweisbar; nicht getestet."),
        instruction=instruction,
        issue_alignment="Issue eingegrenzt", analyst_constraints="Anforderungen einzeln geprüft",
        regression_risks="Anliegende Pfade berücksichtigt", counterexample="None-Eingabe gegen Kontrollfluss verfolgt",
        requirement_checks=checks or [], context_requests=requests or [],
    )


class FakeStructured:
    def __init__(self, responses):
        self.responses = responses
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        parsed = self.responses[len(self.prompts) - 1]
        return {
            "raw": AIMessage(content="", usage_metadata={
                "input_tokens": 200, "output_tokens": 80, "total_tokens": 280,
            }),
            "parsed": parsed, "parsing_error": None,
        }


class FakeModel:
    def __init__(self, structured):
        self.structured = structured

    def with_structured_output(self, *_args, **_kwargs):
        return self.structured


class ReviewerTargetedIntegrationOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "calc.py").write_text(
            "def calc(value):\n    if value is None:\n        return []\n    return [value]\n", encoding="utf-8"
        )
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_hidden.py").write_text(
            "SECRET_TEST_PAYLOAD = 1\n", encoding="utf-8"
        )
        self.state = {
            "repo_path": str(self.root), "issue_description": "Behandle None korrekt",
            "analysis_summary": "Vorsicht mit dem Return in src/calc.py:3",
            "current_patch": (
                "diff --git a/src/calc.py b/src/calc.py\n"
                "@@ -3,1 +3,1 @@\n-        return None\n+        return []\n"
            ),
            "iteration_count": 1, "stagnant_patch_count": 0,
        }

    def _run(self, responses):
        structured = FakeStructured(responses)
        with patch("core.reviewer.validate_current_patch", return_value=PatchValidation(True, "OK")):
            with patch("core.reviewer.make_model", return_value=FakeModel(structured)):
                with collect_metrics(max_total_tokens=500000) as collector:
                    result = reviewer_node(self.state)
                    metrics = collector.snapshot()
        return result, metrics, structured

    def test_precise_prompt_rules_and_individual_checklist(self):
        check = SimpleNamespace(requirement="None als []", source="issue", status="fulfilled",
                                evidence="src/calc.py:3", critical=True)
        result, metrics, model = self._run([answer("accept", checks=[check])])
        self.assertIn("VERBINDLICHER ANFORDERUNGSABGLEICH", str(model.prompts[0][0]))
        self.assertEqual(result["review_checks"]["requirement_checks"][0]["status"], "fulfilled")
        self.assertEqual(result["review_status"], "accepted")
        self.assertEqual(result["review_checks"]["review_model_passes"], 1)
        self.assertEqual(metrics["model_calls"], 1)

    def test_one_targeted_read_and_final_revise_with_two_accounted_calls(self):
        request = SimpleNamespace(path="src/calc.py", line=2, reason="Validierung vor Return")
        check = SimpleNamespace(requirement="Eingabevalidierung bleibt erhalten", source="analyst",
                                status="violated", evidence="src/calc.py:3", critical=True)
        responses = [
            answer("inspect", requests=[request]),
            answer("revise", finding="src/calc.py:3 verletzt die Invariante.",
                   instruction="Stelle den bisherigen Rückgabepfad wieder her.", checks=[check]),
        ]
        result, metrics, model = self._run(responses)
        self.assertEqual(result["review_status"], "needs_revision")
        self.assertEqual(metrics["tokens_by_role"]["reviewer"]["model_calls"], 2)
        self.assertEqual(metrics["total_tokens"], 560)
        self.assertEqual(metrics["test_runs"], 0)
        self.assertEqual(result["review_checks"]["review_model_passes"], 2)
        self.assertEqual(result["review_checks"]["requested_code_sources"], ["src/calc.py"])
        self.assertIn("GEZIELTE REVIEW-NACHLESE", str(model.prompts[1][1]))
        self.assertIn("JETZT ABSCHLIESSEND ENTSCHEIDEN", str(model.prompts[1][1]))

    def test_illegal_test_request_denied_even_on_model_demand(self):
        request = SimpleNamespace(path="tests/test_hidden.py", line=1, reason="Test lesen")
        result, metrics, model = self._run([
            answer("inspect", requests=[request]), answer("accept")
        ])
        self.assertEqual(result["review_status"], "accepted")
        self.assertEqual(result["review_checks"]["requested_code_sources"], [])
        self.assertNotIn("SECRET_TEST_PAYLOAD", str(model.prompts[1][1]))
        self.assertEqual(metrics["model_calls"], 2)

    def test_accept_with_critical_violation_gets_single_consistency_review(self):
        check = SimpleNamespace(requirement="Invariante erhalten", source="analyst",
                                status="violated", evidence="src/calc.py:3", critical=True)
        result, metrics, model = self._run([
            answer("accept", checks=[check]),
            answer("revise", checks=[check], finding="src/calc.py:3 verletzt die Invariante.",
                   instruction="Erhalte den bisherigen Rückgabewert."),
        ])
        self.assertEqual(result["review_status"], "needs_revision")
        self.assertEqual(metrics["model_calls"], 2)
        self.assertIn("KONSISTENZKLÄRUNG", str(model.prompts[1][1]))

    def test_followup_inspect_cannot_loop(self):
        request = SimpleNamespace(path="src/calc.py", line=2, reason="Klären")
        result, metrics, model = self._run([
            answer("inspect", requests=[request]), answer("inspect", requests=[request])
        ])
        self.assertEqual(result["review_status"], "accepted")
        self.assertIn("Maximale einmalige", result["review_feedback"])
        self.assertEqual(len(model.prompts), 2)
        self.assertEqual(metrics["model_calls"], 2)


if __name__ == "__main__":
    unittest.main()
