"""v11: pure Python audit of persisted analyst reports (no API/Docker)."""
import unittest
from core.analysis_handoff import (append_analyst_report, format_analysis_handoff, extract_visible_text)


class AnalystHandoffPureOffline(unittest.TestCase):
    def test_no_report_does_not_infer_any_ai_message(self):
        state = {"messages": ["REVIEWER_NOT_AN_ANALYST"], "analysis_summary": ""}
        result = format_analysis_handoff(state)
        self.assertEqual(result.receipt["status"], "missing")
        self.assertNotIn("REVIEWER_NOT_AN_ANALYST", result.text)

    def test_only_readable_text_from_multimodal_message(self):
        content = [
            {"type": "reasoning", "text": "INTERNAL_REASONING_MUST_NOT_LEAK"},
            {"type": "text", "text": "ANALYSE_IN_TEXT_BLOCK"},
            {"type": "image_url", "image_url": "some-url"},
        ]
        self.assertEqual(extract_visible_text(content), "ANALYSE_IN_TEXT_BLOCK")

    def test_legacy_explicit_analysis_used(self):
        result = format_analysis_handoff({"analysis_summary": "LEGACY_ANALYSIS_987"})
        self.assertEqual(result.receipt["status"], "available")
        self.assertIn("LEGACY_ANALYSIS_987", result.text)
        self.assertTrue(result.latest_report_id.startswith("legacy-"))

    def test_two_analyses_are_kept_and_latest_first(self):
        s = {"analyst_invocations": 0, "iteration_count": 0}
        history = append_analyst_report(s, final_text="FIRST_REPORT_123", completed=True)
        s.update(analysis_history=history, analysis_summary="FIRST_REPORT_123", analyst_invocations=1)
        history = append_analyst_report(s, final_text="SECOND_REPORT_456", completed=True)
        s["analysis_history"] = history
        receipt = format_analysis_handoff(s)
        self.assertEqual(len(receipt.report_ids), 2)
        self.assertLess(receipt.text.index("SECOND_REPORT_456"), receipt.text.index("FIRST_REPORT_123"))
        self.assertNotEqual(history[0]["report_id"], history[1]["report_id"])

    def test_unfinished_second_analysis_preserves_first(self):
        s = {"analyst_invocations": 0}
        s["analysis_history"] = append_analyst_report(s, final_text="PRESERVE_ME", completed=True)
        s["analyst_invocations"] = 1
        s["analysis_history"] = append_analyst_report(s, final_text="IGNORED", completed=False)
        result = format_analysis_handoff(s)
        self.assertIn("PRESERVE_ME", result.text)
        self.assertNotIn("IGNORED", result.text)
        self.assertEqual(result.receipt["last_analyst_attempt_status"], "incomplete")
        self.assertEqual(result.receipt["status"], "available")

    def test_bounded_handoff_prioritizes_latest_and_hash_is_stable(self):
        s = {"analyst_invocations": 0}
        s["analysis_history"] = append_analyst_report(s, final_text="OLD" + "x"*9900, completed=True)
        s["analyst_invocations"] = 1
        s["analysis_history"] = append_analyst_report(s, final_text="NEW" + "z"*9900, completed=True)
        a = format_analysis_handoff(s, max_chars=950)
        b = format_analysis_handoff(s, max_chars=950)
        self.assertLessEqual(len(a.text), 950)
        self.assertIn("NEW", a.text)
        self.assertNotIn("OLD", a.text)
        self.assertTrue(a.receipt["truncated_or_older_omitted"])
        self.assertEqual(a.receipt["text_sha256"], b.receipt["text_sha256"])

    def test_single_long_report_records_truncation(self):
        s = {"analysis_summary": "ONLY_LONG_REPORT" + "x"*15000}
        result = format_analysis_handoff(s, max_chars=800)
        self.assertTrue(result.receipt["truncated_or_older_omitted"])
        self.assertLessEqual(len(result.text), 800)

    def test_report_version_tracks_coding_iteration(self):
        history = append_analyst_report({"iteration_count": 3, "analyst_invocations": 2},
                                        final_text="POST_REVIEW", completed=True)
        self.assertEqual(history[-1]["patch_iteration"], 3)
        self.assertEqual(history[-1]["invocation"], 3)


if __name__ == "__main__":
    unittest.main()
