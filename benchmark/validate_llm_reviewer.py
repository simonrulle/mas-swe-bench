"""Alle Offline-Tests zu Graph, Reviewer, Tester, Handoff und Archiv ausführen.

Keine API-/Docker-Modellaufrufe; Integrationstests verwenden Fake-LLMs.
"""
from __future__ import annotations

import unittest
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    suite = unittest.defaultTestLoader.discover(
        str(root / "tests"), pattern="test_*_offline.py"
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
