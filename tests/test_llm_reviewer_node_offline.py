"""LLM-Review-Node mit Fake-Modell ohne API-Aufruf/ohne Docker ausführen.

Benötigt die normalen Agenten-Abhängigkeiten aus .venv-wsl.
"""
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from benchmark.metrics import collect_metrics
from core.patch_validation import PatchValidation
from core.reviewer import reviewer_node


class FakeStructuredModel:
    def __init__(self, verdict="accept", finding="Keine konkreten Probleme; nicht getestet.", instruction=""):
        self.verdict, self.finding, self.instruction = verdict, finding, instruction
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        from types import SimpleNamespace
        return {
            "raw": AIMessage(content="", usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
            "parsed": SimpleNamespace(verdict=self.verdict, finding=self.finding,
                                      instruction=self.instruction),
            "parsing_error": None,
        }


class FakeModel:
    def __init__(self, structured):
        self.structured = structured

    def with_structured_output(self, *_args, **_kwargs):
        return self.structured


class ReviewerNodeOffline(unittest.TestCase):
    def setUp(self):
        self.state = {
            "repo_path": "/tmp/not-used-by-mock", "issue_description": "Fix foo",
            "current_patch": "diff --git a/foo.py b/foo.py", "iteration_count": 1,
            "stagnant_patch_count": 0,
        }

    def _run(self, model):
        with patch('core.reviewer.validate_current_patch', return_value=PatchValidation(True, 'Patch anwendbar')):
            with patch('core.reviewer.make_model', return_value=FakeModel(model)):
                with collect_metrics(max_total_tokens=50000) as collector:
                    update = reviewer_node(self.state)
                    metrics = collector.snapshot()
        return update, metrics

    def test_accept_counts_tokens_but_no_tests(self):
        fake = FakeStructuredModel()
        update, metrics = self._run(fake)
        self.assertEqual(update['review_status'], 'accepted')
        self.assertEqual(update['test_status'], 'unavailable')
        self.assertEqual(metrics['test_runs'], 0)
        self.assertEqual(metrics['tokens_by_role']['reviewer']['model_calls'], 1)

    def test_concrete_revision(self):
        fake = FakeStructuredModel('revise', 'foo.py Zeile 2 fehlt', 'Ergänze die Prüfung')
        update, _ = self._run(fake)
        self.assertEqual(update['review_status'], 'needs_revision')
        self.assertIn('Ergänze', update['review_feedback'])

    def test_vague_revision_does_not_loop(self):
        fake = FakeStructuredModel('revise', 'Vielleicht falsch', '')
        update, _ = self._run(fake)
        self.assertEqual(update['review_status'], 'accepted')

    def test_no_patch_skips_llm(self):
        fake = FakeStructuredModel()
        with patch('core.reviewer.validate_current_patch', return_value=PatchValidation(False, 'NO_PATCH')):
            with patch('core.reviewer.make_model', return_value=FakeModel(fake)):
                update = reviewer_node(self.state)
        self.assertEqual(update['review_status'], 'needs_revision')
        self.assertEqual(fake.calls, 0)

    def test_stagnant_patch_skips_llm(self):
        fake = FakeStructuredModel()
        self.state['stagnant_patch_count'] = 1
        with patch('core.reviewer.make_model', return_value=FakeModel(fake)):
            update = reviewer_node(self.state)
        self.assertEqual(update['termination_reason'], 'no_patch_progress')
        self.assertEqual(fake.calls, 0)


if __name__ == '__main__':
    unittest.main()
