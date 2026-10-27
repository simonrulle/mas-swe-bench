"""Lokale, repositorygebundene Werkzeuge. Keine OpenAI-seitige Ausführung."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from langchain_core.tools import tool

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".venv-wsl",
    "__pycache__",
    ".pytest_cache",
    "workspace_repos",
    "results",
}

class RepositoryTools:
    def __init__(self, repo_path: str | Path):
        self.root = Path(repo_path).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Repository-Pfad ist kein Verzeichnis")

    def _path(self, name: str, *, writing: bool = False) -> Path:
        if not name or Path(name).is_absolute():
            raise ValueError("Nur relative Dateipfade sind erlaubt")
        target = (self.root / name).resolve(strict=False)
        if not target.is_relative_to(self.root):
            raise ValueError("Pfad außerhalb des Repositories")
        if writing and self._protected(target.relative_to(self.root)):
            raise ValueError("Testdateien und geschützte Verzeichnisse dürfen nicht verändert werden")
        return target

    @staticmethod
    def _protected(relative: Path) -> bool:
        parts = relative.parts
        name = relative.name.lower()
        return (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py") or any(
            part.lower() in {"tests", "test", ".git", ".github"} for part in parts
        )

    def build(self):
        @tool
        def list_files(subdirectory: str = "") -> str:
            """Listet bis zu 200 Quelldateien in einem Repository-Unterordner auf."""
            folder = self._path(subdirectory or ".")
            if not folder.is_dir():
                return "ERROR: Kein Verzeichnis"
            files = []
            for path in folder.rglob("*"):
                if path.is_file() and not any(p in {".git", ".venv", "venv", "__pycache__"} for p in path.parts):
                    files.append(str(path.relative_to(self.root)))
                    if len(files) >= 200:
                        break
            return "\n".join(sorted(files)) or "(keine Dateien)"

        @tool
        def read_file(file_path: str) -> str:
            """Liest eine Repository-Datei, maximal 40000 Zeichen."""
            try:
                path = self._path(file_path)
                return path.read_text(encoding="utf-8")[:40000]
            except (OSError, ValueError, UnicodeError) as exc:
                return f"ERROR: {exc}"

        @tool
        def search_code(query: str) -> str:
            """Sucht einen wörtlichen Text in Repository-Dateien (maximal 100 Treffer)."""
            if not query or len(query) > 200:
                return "ERROR: Ungültiger Suchbegriff"
            matches = []
            for path in self.root.rglob("*.py"):
                if any(part in EXCLUDED_DIRS for part in path.parts):
                    continue
                if any(p in {".git", ".venv", "venv", "__pycache__"} for p in path.parts):
                    continue
                if not path.resolve().is_relative_to(self.root):
                    continue
                try:
                    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                        if query in line:
                            matches.append(f"{path.relative_to(self.root)}:{line_number}: {line[:200]}")
                            if len(matches) >= 100:
                                return "\n".join(matches)
                except (OSError, UnicodeError):
                    continue
            return "\n".join(matches) or "Keine Treffer"

        @tool
        def apply_patch(patch: str) -> str:
            """Wendet einen Unified-Diff-Patch auf erlaubte Quellcodedateien an."""
            patch = normalize_patch(patch)
            if not patch or len(patch) > 200_000:
                return "ERROR: Patch leer oder zu groß"
            if "GIT binary patch" in patch or "Binary files" in patch:
                return "ERROR: Binäre Patches sind nicht erlaubt"
            paths = []
            for line in patch.splitlines():
                if line.startswith("diff --git "):
                    match = re.fullmatch(r"diff --git a/(.+) b/(.+)", line)
                    if not match or match.group(1) != match.group(2):
                        return "ERROR: Nur Änderungen an bestehenden Dateien erlaubt"
                    paths.append(match.group(1))
                elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ", "new file mode ", "deleted file mode ")):
                    return "ERROR: Dateioperation nicht erlaubt"
                elif line.startswith(("--- ", "+++ ")):
                    prefix = "--- a/" if line.startswith("--- ") else "+++ b/"
                    if not line.startswith(prefix):
                        return "ERROR: Ungültiger Patch-Dateipfad"
                    paths.append(line[len(prefix):])
            if not paths:
                return "ERROR: Keine Patch-Dateien erkannt"
            try:
                for name in paths:
                    path = self._path(name, writing=True)
                    if not path.is_file() or path.is_symlink():
                        return "ERROR: Nur bestehende reguläre Dateien erlaubt"
            except ValueError as exc:
                return f"ERROR: {exc}"
            for args in (["git", "apply", "--check", "--", "-"], ["git", "apply", "--", "-"]):
                result = subprocess.run(args, input=patch, text=True, capture_output=True,
                                        cwd=self.root, timeout=20, check=False)
                if result.returncode != 0:
                    return f"ERROR: git apply fehlgeschlagen: {result.stderr[:3000]}"
            return "SUCCESS: Patch angewendet"

        @tool
        def get_git_diff() -> str:
            """Gibt die aktuellen nicht gestagten Codeänderungen als Unified Diff zurück."""
            result = subprocess.run(["git", "diff", "--"], cwd=self.root,
                                    capture_output=True, text=True, timeout=20, check=False)
            return result.stdout[:100000] if result.returncode == 0 else f"ERROR: {result.stderr}"

        return [list_files, read_file, search_code, apply_patch, get_git_diff]


def run_local_tests(repo_path: str | Path, test_path: str = "test_calculator.py", timeout: int = 60) -> dict:
    """Deterministischer lokaler Smoke-Test; keine offizielle SWE-bench-Evaluation."""
    repo = RepositoryTools(repo_path)
    target = repo._path(test_path)
    if not target.is_file():
        raise FileNotFoundError(target)
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", test_path],
                                cwd=repo.root, capture_output=True, text=True,
                                timeout=timeout, check=False)
        return {"exit_code": result.returncode, "passed": result.returncode == 0,
                "output": (result.stdout + "\n" + result.stderr)[-12000:]}
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "passed": False, "output": f"Timeout nach {timeout}s"}


def normalize_patch(patch: str) -> str:
    """Ergänzt bei einfachen Unified Diffs die Git-Pfadpräfixe."""
    lines = patch.splitlines(keepends=True)

    normalized = []

    for line in lines:
        if line.startswith("--- ") and not line.startswith("--- a/"):
            path = line[4:].strip()
            if path != "/dev/null":
                line = f"--- a/{path}\n"

        elif line.startswith("+++ ") and not line.startswith("+++ b/"):
            path = line[4:].strip()
            if path != "/dev/null":
                line = f"+++ b/{path}\n"

        normalized.append(line)

    return "".join(normalized)