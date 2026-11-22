"""Offline-Tests: Jede einzelne Ergebnis-JSON landet im Archiv, ohne Datenverlust."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from benchmark import results


class ArchiveOneResultTest(unittest.TestCase):
    def test_archives_two_individual_runs_without_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'results'
            root.mkdir()
            archive = root / 'Archiv'
            with patch.object(results, 'RESULTS_DIRECTORY', root), patch.object(results, 'ARCHIVE_DIRECTORY', archive):
                for i in (1, 2):
                    src = root / f'run_{i}.json'
                    src.write_text(json.dumps({'split': 'test', 'n': i}))
                    target = results.archive_result(src)
                    self.assertEqual(target.parent, archive)
                    self.assertFalse(src.exists())
                    self.assertEqual(json.loads(target.read_text())['n'], i)
                self.assertEqual(len(list(archive.glob('*.json'))), 2)

    def test_refuses_overwrite_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'results'
            root.mkdir()
            archive = root / 'Archiv'
            archive.mkdir()
            source = root / 'run.json'
            target = archive / 'run.json'
            source.write_text('{"version": 2}')
            target.write_text('{"version": 1}')
            with patch.object(results, 'RESULTS_DIRECTORY', root), patch.object(results, 'ARCHIVE_DIRECTORY', archive):
                with self.assertRaises(FileExistsError):
                    results.archive_result(source)
                self.assertEqual(source.read_text(), '{"version": 2}')
                self.assertEqual(target.read_text(), '{"version": 1}')

    def test_refuses_files_outside_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'results'
            root.mkdir()
            outside = Path(folder) / 'outside.json'
            outside.write_text('{}')
            with patch.object(results, 'RESULTS_DIRECTORY', root), patch.object(results, 'ARCHIVE_DIRECTORY', root / 'Archiv'):
                with self.assertRaises(ValueError):
                    results.archive_result(outside)


if __name__ == '__main__':
    unittest.main()
