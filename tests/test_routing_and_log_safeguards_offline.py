"""Routing und Kommunikationssicherheit ohne API/Docker/Graph-Instanz."""
from __future__ import annotations

import unittest

from core.limits import cyclic_next
from benchmark.communication import _visible_message_content


class CyclicRouteSafety(unittest.TestCase):
    def test_missing_review_does_not_trigger_revision(self):
        self.assertEqual(cyclic_next({"test_status": "unavailable"}), "end")

    def test_stagnating_patch_terminates(self):
        self.assertEqual(cyclic_next({
            "review_status": "needs_revision", "stagnant_patch_count": 1,
            "iteration_count": 1,
        }), "end")

    def test_concrete_negative_review_allows_revision(self):
        self.assertEqual(cyclic_next({
            "review_status": "needs_revision", "stagnant_patch_count": 0,
            "iteration_count": 1, "test_status": "reproduction_unresolved",
        }), "coder")

    def test_infrastructure_error_is_not_automatic_patch_rejection(self):
        self.assertEqual(cyclic_next({
            "review_status": "accepted", "iteration_count": 1,
            "test_status": "unavailable",
        }), "end")


class LogSafety(unittest.TestCase):
    def test_encrypted_reasoning_is_not_serialized_as_answer(self):
        blocks = [
            {"type": "reasoning", "encrypted_content": "VERY_LONG_SECRET_BLOCK"},
            {"type": "text", "text": "Der Patch adressiert den gemeldeten Fehler."},
        ]
        text = _visible_message_content(blocks)
        self.assertNotIn("VERY_LONG_SECRET_BLOCK", text)
        self.assertIn("Der Patch", text)


if __name__ == "__main__":
    unittest.main()
