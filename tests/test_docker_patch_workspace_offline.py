"""Offline-Regressionsprüfungen für die Patch-Übergabe nach /testbed.

Keine Docker-Images, LLMs, Netzwerkzugriffe oder SWE-bench-Bewertungstests.
"""
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from core.docker_patch_workspace import PATCH_TARGET, prepare_patch_workspace


def git(repository: Path, *args: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args], cwd=repository, capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return result


class DockerPatchWorkspaceOffline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repository = self.root / "repository"
        self.repository.mkdir()
        git(self.repository, "init", "-q")
        git(self.repository, "config", "user.email", "offline@example.invalid")
        git(self.repository, "config", "user.name", "Offline Validation")
        (self.repository / "example.py").write_text("answer = 1\n", encoding="utf-8")
        git(self.repository, "add", "example.py")
        git(self.repository, "commit", "-qm", "baseline")

    def test_modified_files_are_sent_as_diff_only(self):
        (self.repository / "example.py").write_text("answer = 2\n", encoding="utf-8")
        patch, setup_script = prepare_patch_workspace(self.repository, self.root / "metadata")
        self.assertIn("+answer = 2", patch.read_text(encoding="utf-8"))
        self.assertIn(PATCH_TARGET, setup_script)
        self.assertIn("INFRA_TESTBED_WRONG_COMMIT", setup_script)
        self.assertIn("git apply --check", setup_script)
        self.assertNotIn("PYTHONPATH", setup_script)
        self.assertNotIn("cp -a", setup_script)

        fresh = self.root / "fresh"
        git(self.repository, "clone", "-q", str(self.repository), str(fresh))
        git(fresh, "apply", "--check", str(patch))
        git(fresh, "apply", str(patch))
        self.assertEqual((fresh / "example.py").read_text(encoding="utf-8"), "answer = 2\n")

    def test_clean_baseline_produces_empty_patch(self):
        patch, setup_script = prepare_patch_workspace(self.repository, self.root / "metadata")
        self.assertEqual(patch.read_bytes(), b"")
        self.assertIn("if [ -s", setup_script)

    def _run_preflight(self, checkout: Path, patch: Path, setup_script: str):
        """Führt nur das Setup-Skript in einem temporären Test-Git-Repo aus."""
        script = setup_script.replace(
            "cd /testbed\n", f"cd {shlex.quote(str(checkout))}\n", 1
        ).replace(PATCH_TARGET, shlex.quote(str(patch)))
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, check=False,
        )

    def _clone_base(self, name: str) -> Path:
        checkout = self.root / name
        git(self.repository, "clone", "-q", str(self.repository), str(checkout))
        git(checkout, "config", "user.email", "offline@example.invalid")
        git(checkout, "config", "user.name", "Offline Validation")
        return checkout

    def test_swebench_setup_commit_is_accepted_and_agent_patch_applied(self):
        """Zusätzlicher Setup-Commit hinter dem Basis-Commit ist erlaubt."""
        (self.repository / "example.py").write_text("answer = 2\n", encoding="utf-8")
        patch, setup_script = prepare_patch_workspace(self.repository, self.root / "metadata")
        checkout = self._clone_base("prepared-testbed")
        git(checkout, "commit", "--allow-empty", "-qm", "SWE-bench")
        result = self._run_preflight(checkout, patch, setup_script)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((checkout / "example.py").read_text(encoding="utf-8"), "answer = 2\n")

    def test_divergent_commit_is_rejected(self):
        """Unverwandter HEAD darf trotz vorhandenem Basis-Commit nicht passieren."""
        patch, setup_script = prepare_patch_workspace(self.repository, self.root / "metadata")
        checkout = self._clone_base("unrelated-testbed")
        git(checkout, "checkout", "-q", "--orphan", "unrelated")
        git(checkout, "rm", "-q", "-rf", ".")
        (checkout / "example.py").write_text("answer = 1\n", encoding="utf-8")
        git(checkout, "add", "example.py")
        git(checkout, "commit", "-qm", "independent-root")
        result = self._run_preflight(checkout, patch, setup_script)
        self.assertEqual(result.returncode, 78, result.stdout + result.stderr)
        self.assertIn("INFRA_TESTBED_WRONG_COMMIT", result.stdout)

    def test_setup_commit_with_conflicting_source_change_is_rejected(self):
        """Ein Setup-Commit darf nicht stillschweigend Agenten-Diffs verfälschen."""
        (self.repository / "example.py").write_text("answer = 2\n", encoding="utf-8")
        patch, setup_script = prepare_patch_workspace(self.repository, self.root / "metadata")
        checkout = self._clone_base("conflicting-testbed")
        (checkout / "example.py").write_text("other = 999\n", encoding="utf-8")
        git(checkout, "add", "example.py")
        git(checkout, "commit", "-qm", "SWE-bench-preparation-changed-source")
        result = self._run_preflight(checkout, patch, setup_script)
        self.assertEqual(result.returncode, 78, result.stdout + result.stderr)
        self.assertIn("INFRA_TESTBED_PATCH_NOT_APPLICABLE", result.stdout)
        self.assertEqual((checkout / "example.py").read_text(encoding="utf-8"), "other = 999\n")


if __name__ == "__main__":
    unittest.main()
