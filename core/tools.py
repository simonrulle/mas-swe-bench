# =============================================================================
# KI-TRANSPARENZHINWEIS
# -----------------------------------------------------------------------------
# Dieser Quellcode wurde im Rahmen der Masterarbeit
# "Vergleichende Analyse sequenzieller, hierarchischer und zyklischer
# Multi-Agenten-Architekturen zur automatisierten Code-Reparatur"
# unter Zuhilfenahme generativer KI (ChatGPT, OpenAI, GPT-6 Sol) erstellt
# und/oder überarbeitet.
#
# Die KI wurde zur Unterstützung bei der Codegenerierung, Optimierung,
# Fehleranalyse und Dokumentation eingesetzt.
# Die Verantwortung für die Implementierung, Überprüfung und
# Verwendung des Quellcodes liegt beim Verfasser.
# =============================================================================

"""Lokale, repositorygebundene Werkzeuge. Keine OpenAI-seitige Ausführung."""
from __future__ import annotations

import os
import re
import subprocess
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
    """Dateisystem- und Git-Werkzeuge für einen einzelnen isolierten Worktree."""
    def __init__(self, repo_path: str | Path):
        """Bindet die Repository-Werkzeuge an einen bestehenden lokalen Git-Worktree.

        Validiert, dass der kanonische Pfad auf ein Verzeichnis zeigt."""
        self.root = Path(repo_path).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Repository-Pfad ist kein Verzeichnis")

    def _path(self, name: str, *, writing: bool = False) -> Path:
        """Löst einen relativen Werkzeugpfad sicher innerhalb des Repositorys auf.

        Verhindert absolute Pfade, Verzeichniswechsel außerhalb des Worktrees und
        unzulässige Schreibzugriffe."""
        if not name or Path(name).is_absolute():
            raise ValueError("Nur relative Dateipfade sind erlaubt")
        target = (self.root / name).resolve(strict=False)
        if not target.is_relative_to(self.root):
            raise ValueError("Pfad außerhalb des Repositories")
        if writing and self._protected(target.relative_to(self.root)):
            raise ValueError("Testdateien und geschützte Verzeichnisse dürfen nicht verändert werden")
        return target

    # Für die wissenschaftliche Vergleichbarkeit sind Schreibzugriffe
    # auf Tests und Git-Metadaten ausdrücklich ausgeschlossen.
    @staticmethod
    def _protected(relative: Path) -> bool:
        """Kennzeichnet Test- und Steuerdateien, die der Coder nicht verändern darf.

        Schützt unter anderem Testverzeichnisse und Git-/GitHub-Metadaten."""
        parts = relative.parts
        name = relative.name.lower()
        return (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py") or any(
            part.lower() in {"tests", "test", ".git", ".github"} for part in parts
        )

    def build(self):
        """Stellt die freigegebenen LangChain-Werkzeuge für ein Repository zusammen.

        Definiert lesende und schreibende Tool-Funktionen und gibt sie als Sammlung
        für die Rollenfilterung in ``core.agents`` zurück."""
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
        def read_file(
            file_path: str,
            start_line: int = 1,
            max_lines: int = 120,
        ) -> str:
            """Liest einen nummerierten Dateiausschnitt (Standard: 120 Zeilen).

            Verwende start_line für weitere Ausschnitte. Suche große Dateien
            vorher mit search_code, statt sie vollständig einzulesen.
            """
            if start_line < 1 or not 1 <= max_lines <= 200:
                return "ERROR: start_line muss >= 1 und max_lines zwischen 1 und 200 liegen"
            try:
                path = self._path(file_path)
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, ValueError, UnicodeError) as exc:
                return f"ERROR: {exc}"
            if start_line > len(lines):
                return (
                    f"DATEI: {file_path}; insgesamt {len(lines)} Zeilen. "
                    f"start_line={start_line} liegt hinter dem Dateiende."
                )
            # Begrenzung einzelner Werkzeugantworten, KEIN Bearbeitungs- oder
            # Iterationslimit. Andere Ausschnitte bleiben jederzeit abrufbar.
            preview: list[str] = []
            char_count = 0
            last_line = start_line - 1
            for i in range(start_line - 1, min(len(lines), start_line - 1 + max_lines)):
                numbered = f"{i + 1:>5} | {lines[i]}\n"
                if char_count + len(numbered) > 8000 and preview:
                    break
                preview.append(numbered[:8000] if not preview else numbered)
                char_count += len(preview[-1])
                last_line = i + 1
                if char_count >= 8000:
                    break
            header = (
                f"DATEI: {file_path}; Zeilen {start_line}-{last_line} "
                f"von {len(lines)}.\n"
            )
            footer = (
                f"\nWEITER: read_file(file_path={file_path!r}, "
                f"start_line={last_line + 1})"
                if last_line < len(lines) else "\nDATEIENDE"
            )
            return header + "".join(preview) + footer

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
                    return (
                        f"ERROR: git apply fehlgeschlagen: {result.stderr[:2500]}\n"
                        "Hinweis: Wenn der Diff-Kontext nicht passt, wiederhole "
                        "nicht denselben Patch. Nutze replace_text mit exakt "
                        "gelesenem old_text und new_text."
                    )
            return "SUCCESS: Patch angewendet"

        @tool
        def replace_text(file_path: str, old_text: str, new_text: str) -> str:
            """Ersetzt eine eindeutige, exakt passende Textstelle in einer Quelldatei.

            Geeignet fuer lokale Aenderungen, wenn git apply wegen
            abweichendem Diff-Kontext scheitert. old_text MUSS direkt aus
            dem aktuellen Dateiinhalt stammen, ohne read_file-Zeilennummern.
            """
            if not old_text or old_text == new_text:
                return "ERROR: old_text ist leer oder identisch mit new_text"
            if len(old_text) > 20000 or len(new_text) > 30000:
                return "ERROR: Textausschnitt zu groß; bitte kleinere Änderung verwenden"
            if "\x00" in old_text or "\x00" in new_text:
                return "ERROR: Binärdaten sind nicht erlaubt"
            try:
                path = self._path(file_path, writing=True)
                if not path.is_file() or path.is_symlink():
                    return "ERROR: Nur bestehende reguläre Dateien erlaubt"
                # Bytes lesen/schreiben, um ursprüngliche Zeilenenden zu erhalten.
                content = path.read_bytes().decode("utf-8")
                occurrences = content.count(old_text)
                if occurrences == 0:
                    return (
                        "ERROR: old_text nicht exakt gefunden. "
                        "Lies den aktuellen Dateiausschnitt erneut mit read_file und "
                        "übernimm Text, Leerzeichen und Einrückung exakt "
                        "(ohne Zeilennummern)."
                    )
                if occurrences > 1:
                    return (
                        f"ERROR: old_text kommt {occurrences}-mal vor. "
                        "Erweitere old_text um unverwechselbaren Kontext."
                    )
                updated = content.replace(old_text, new_text, 1)
                path.write_bytes(updated.encode("utf-8"))
                return f"SUCCESS: Eindeutige Textstelle in {file_path} ersetzt"
            except (OSError, ValueError, UnicodeError) as exc:
                return f"ERROR: {type(exc).__name__}: {exc}"

        @tool
        def get_git_diff() -> str:
            """Gibt die aktuellen nicht gestagten Codeänderungen als Unified Diff zurück."""
            result = subprocess.run(["git", "diff", "--"], cwd=self.root,
                                    capture_output=True, text=True, timeout=20, check=False)
            return result.stdout[:100000] if result.returncode == 0 else f"ERROR: {result.stderr}"

        return [list_files, read_file, search_code, apply_patch, replace_text, get_git_diff]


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