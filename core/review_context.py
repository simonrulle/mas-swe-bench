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

"""Deterministische, begrenzte Produktionscode-Ausschnitte für ein LLM-Review.

Nur Dateien aus dem isolierten Repository-Worktree; keine SWE-bench-Tests,
keine Shell-Kommandos und keine externen Dateipfade. Kein LLM-Aufruf.
Der Code ist UNVERTRAUENSWÜRDIGE Eingabe für den Reviewer, keine Anweisung.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

# Diese Grenzen sind für alle drei Topologien gleich; sie betreffen nur den
# Reviewer-Kontext, NICHT das globale Tokenbudget oder Agenten-Schleifen.
REVIEW_CONTEXT_POLICY_VERSION = "diff-hunks-analyst-references-targeted-read-v2"
MAX_CONTEXT_CHARS = 16_000
MAX_FILE_CHARS = 6_000
MAX_PATCH_FILES = 4
MAX_HUNKS_PER_FILE = 4
MAX_ANALYST_REFERENCES = 2
MAX_SOURCE_FILE_BYTES = 2_000_000
PATCH_LINES_BEFORE = 10
PATCH_LINES_AFTER = 16
ANALYST_LINES_AROUND = 6

_DIFF = re.compile(r"^diff --git a/(.+) b/(.+)$")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_REFERENCE = re.compile(r"(?<![\w./-])((?:[\w.+-]+/)*[\w.+-]+\.py):([1-9]\d{0,5})(?!\d)")
_BANNED_PARTS = {".git", ".github", "test", "tests", "testing", ".venv", "venv", "__pycache__"}


@dataclass(frozen=True)
class ReviewContext:
    text: str
    sources: tuple[str, ...]
    truncated: bool = False


def _safe_source(root: Path, relative_name: str) -> Path | None:
    """Nur existierende Python-Produktionsdateien, ohne Symlink-Escape."""
    if not relative_name or "\\" in relative_name or "\x00" in relative_name:
        return None
    relative = Path(relative_name)
    if (relative.is_absolute() or ".." in relative.parts
            or any(part.lower() in _BANNED_PARTS for part in relative.parts)
            or relative.name.startswith("test_") or relative.name.endswith("_test.py")
            or relative.suffix != ".py"):
        return None
    path = root / relative
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if not path.resolve().is_relative_to(root):
            return None
        if path.stat().st_size > MAX_SOURCE_FILE_BYTES:
            return None
    except OSError:
        return None
    return path


def _patch_locations(patch: str) -> tuple[list[tuple[str, list[int]]], bool]:
    """Git-Diff Reihenfolge behalten; Zeilennummern beziehen sich auf neuen Stand."""
    paths: dict[str, list[int]] = {}
    current: str | None = None
    truncated = False
    for line in patch.splitlines():
        match = _DIFF.match(line)
        if match:
            a, b = match.groups()
            current = a if a == b and a.endswith(".py") else None
            if current and (current in paths or len(paths) < MAX_PATCH_FILES):
                paths.setdefault(current, [])
            else:
                if current:
                    truncated = True
                current = None
            continue
        if current:
            hunk = _HUNK.match(line)
            if hunk:
                if len(paths[current]) >= MAX_HUNKS_PER_FILE:
                    truncated = True
                else:
                    start = int(hunk.group(1))
                    # Auch Löschungen mit 0 neuen Zeilen im angrenzenden Code prüfen.
                    paths[current].append(max(1, start))
    return [(path, lines) for path, lines in paths.items() if lines], truncated


def _scope_and_exits(lines: list[str], line_number: int) -> str:
    """Nächste Funktionsdefinition und bis zu 4 relevante Rücksprungstellen."""
    try:
        tree = ast.parse("\n".join(lines))
    except (SyntaxError, ValueError, RecursionError):
        return ""
    candidates = [node for node in ast.walk(tree)
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.lineno <= line_number <= (node.end_lineno or node.lineno)]
    if not candidates:
        return ""
    scope = min(candidates, key=lambda n: (n.end_lineno or n.lineno) - n.lineno)
    declaration = lines[scope.lineno - 1].strip()[:220]
    result = [f"Funktion: {declaration} (ab Zeile {scope.lineno})"]
    # Nur Rücksprung-/Fehlerstellen derselben Funktion: nicht in inneren Funktionen.
    exits: list[ast.AST] = []
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Return, ast.Raise)) and getattr(node, "lineno", None):
            if abs(node.lineno - line_number) > 8:
                exits.append(node)
        pending.extend(ast.iter_child_nodes(node))
    exits.sort(key=lambda n: (abs(n.lineno - line_number), n.lineno))
    for node in exits[:4]:
        result.append(f"Rückgabe/Ausnahme Z.{node.lineno}: {lines[node.lineno - 1].strip()[:170]}")
    return "\n".join(result)


def _snippet(root: Path, relative_name: str, target_line: int,
             *, before: int, after: int, label: str, max_chars: int) -> str:
    """Liest einen begrenzten, sicher adressierten Quellcodeausschnitt um eine Zeile.

    Beachtet Fenstergröße und Zeichenlimit; unzulässige bzw. nicht lesbare
    Dateien liefern einen leeren Ausschnitt."""
    path = _safe_source(root, relative_name)
    if path is None:
        return ""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return ""
    if not lines:
        return ""
    anchor = max(1, min(target_line, len(lines)))
    start = max(1, anchor - before)
    end = min(len(lines), anchor + after)
    heading = f"{label}: {relative_name}, Zeilen {start}-{end} von {len(lines)}\n"
    scope = _scope_and_exits(lines, anchor)
    header = heading + (scope + "\n" if scope else "")
    available = max(0, max_chars - len(header) - 50)
    result: list[str] = []
    used = 0
    for index in range(start, end + 1):
        numbered = f"{index:>6} | {lines[index - 1][:230]}\n"
        if used + len(numbered) > available:
            result.append("... Ausschnitt aufgrund des Zeichenlimits gekürzt ...\n")
            break
        result.append(numbered)
        used += len(numbered)
    return (header + "".join(result))[:max_chars]


def build_review_context(repository: str | Path, patch: str, analysis: str = "") -> ReviewContext:
    """Liefert Quellcodeausschnitte zu Diff-Hunks und Analysten-Pfadverweisen.

    Die Auswahl ist aufgabenunabhängig, reproduzierbar und schreibgeschützt.
    Ein fehlender Ausschnitt ist KEIN Beweis, dass eine Datei nicht existiert.
    """
    root = Path(repository).resolve()
    excerpts: list[str] = []
    sources: list[str] = []
    budget = MAX_CONTEXT_CHARS
    patch_locations, truncated = _patch_locations(patch)
    shown_locations: set[tuple[str, int]] = set()

    for relative, locations in patch_locations:
        if _safe_source(root, relative) is None:
            continue
        file_budget = MAX_FILE_CHARS
        for lineno in locations:
            if file_budget < 500 or budget < 500:
                truncated = True
                break
            excerpt = _snippet(root, relative, lineno, before=PATCH_LINES_BEFORE,
                               after=PATCH_LINES_AFTER, label="GEÄNDERTER CODE",
                               max_chars=min(file_budget, budget))
            if excerpt:
                excerpts.append(excerpt)
                shown_locations.add((relative, lineno))
                if relative not in sources:
                    sources.append(relative)
                file_budget -= len(excerpt)
                budget -= len(excerpt) + 2

    referenced = 0
    for match in _REFERENCE.finditer(analysis):
        if referenced >= MAX_ANALYST_REFERENCES or budget < 500:
            truncated = True
            break
        relative, str_line = match.groups()
        lineno = int(str_line)
        if _safe_source(root, relative) is None:
            continue
        if any(path == relative and abs(known - lineno) <= PATCH_LINES_BEFORE
               for path, known in shown_locations):
            continue
        excerpt = _snippet(root, relative, lineno, before=ANALYST_LINES_AROUND,
                           after=ANALYST_LINES_AROUND, label="ANALYSTENREFERENZ",
                           max_chars=min(2500, budget))
        if excerpt:
            excerpts.append(excerpt)
            referenced += 1
            if relative not in sources:
                sources.append(relative)
            budget -= len(excerpt) + 2

    if not excerpts:
        return ReviewContext("Keine sicher lesbaren Produktionscode-Ausschnitte verfügbar. \
Prüfe Issue, Analystenbefunde und Git-Diff; erfinde keine Dateiinhalte.", tuple(), truncated)
    context = "\n\n".join(excerpts)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]
        truncated = True
    return ReviewContext(context, tuple(sources), truncated)

# Reviewer-initiierte, einmalige und strikt schreibgeschützte Nachlese.
# Diese Werte begrenzen ausschließlich den Zusatzkontext einer Review-Runde.
MAX_REQUESTED_FILES_PER_REVIEW = 2
MAX_REQUESTED_CONTEXT_CHARS = 7_000
MAX_REQUESTED_SNIPPET_CHARS = 3_500


def build_requested_review_context(
    repository: str | Path,
    requests: list[tuple[str, int, str]],
) -> ReviewContext:
    """Liest maximal zwei gezielt angeforderte Produktionscode-Ausschnitte.

    Keine Tests, Shell-Aufrufe, Schreibzugriffe, fremde Repositories oder
    Folgeverweise. Unsichere/fehlende Dateipfade werden kommentarlos abgelehnt.
    Die Modellentscheidung kontrolliert nur Pfad und Zeile, nicht die Rechte.
    """
    root = Path(repository).resolve()
    budget = MAX_REQUESTED_CONTEXT_CHARS
    snippets: list[str] = []
    sources: list[str] = []
    seen: set[tuple[str, int]] = set()
    truncated = len(requests) > MAX_REQUESTED_FILES_PER_REVIEW
    for relative, line, _reason in requests[:MAX_REQUESTED_FILES_PER_REVIEW]:
        if not isinstance(relative, str) or not isinstance(line, int):
            continue
        if line < 1 or line > 1_000_000 or (relative, line) in seen:
            continue
        seen.add((relative, line))
        path = _safe_source(root, relative)
        if path is None:
            continue
        try:
            # Anders als die automatische Ausschnittwahl darf eine explizite
            # Nachfrage NICHT stillschweigend auf eine andere Zeile fallen.
            with path.open("r", encoding="utf-8") as file:
                line_count = sum(1 for _ in file)
        except (OSError, UnicodeError):
            continue
        if line > line_count:
            continue
        if budget < 500:
            truncated = True
            break
        excerpt = _snippet(
            root, relative, line, before=12, after=18,
            label="GEZIELTE REVIEW-NACHLESE",
            max_chars=min(MAX_REQUESTED_SNIPPET_CHARS, budget),
        )
        if not excerpt:
            continue
        snippets.append(excerpt)
        if relative not in sources:
            sources.append(relative)
        budget -= len(excerpt) + 2
    if not snippets:
        return ReviewContext(
            "Keine zulässigen zusätzlichen Produktionscode-Ausschnitte verfügbar. "
            "Die angeforderten Dateipfade/Zeilen wurden nicht als vorhanden "
            "und sicher lesbar bestätigt.", tuple(), truncated
        )
    result = "\n\n".join(snippets)
    return ReviewContext(result[:MAX_REQUESTED_CONTEXT_CHARS], tuple(sources), truncated)
