"""Store each run JSON safely; move it into Archiv after final evaluation.

During a run the JSON remains in results/ so the independent SWE-bench
evaluator can update that exact file. After it finishes, the runner archives
it with no overwrites. Older legacy JSON files are still archived on save.

One-off migration (dry run first):
    python -m benchmark.results
    python -m benchmark.results --apply
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
from typing import Any, Iterator


RESULTS_DIRECTORY = Path(__file__).resolve().parents[1] / "results"
ARCHIVE_DIRECTORY = RESULTS_DIRECTORY / "Archiv"
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_.-]+\Z")
_RUN_TIME = re.compile(r"\d{8}T\d{6}Z")


@contextmanager
def _archive_lock() -> Iterator[None]:
    """Prevent simultaneous agent runs from archiving each other's output."""
    ARCHIVE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with (ARCHIVE_DIRECTORY / ".archive.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _archive_older_than(keep: Path, *, dry_run: bool = False) -> list[tuple[Path, Path]]:
    """Move only top-level result JSON files, never overwrite archived files."""
    operations: list[tuple[Path, Path]] = []
    for previous in sorted(RESULTS_DIRECTORY.glob("*.json")):
        if previous == keep:
            continue
        target = ARCHIVE_DIRECTORY / previous.name
        if target.exists():
            raise FileExistsError(
                f"Archiv-Zieldatei existiert bereits; nichts überschreiben: {target}"
            )
        operations.append((previous, target))
    if not dry_run:
        for previous, target in operations:
            # Source and archive are on the same filesystem; rename is atomic.
            previous.rename(target)
    return operations


def save_result(result: dict[str, Any]) -> Path:
    """Write one atomic JSON, then archive all older run JSON files."""
    architecture = result["architecture"]
    instance_id = result["instance_id"]
    run_id = result["run_id"]
    for component in (architecture, instance_id, run_id):
        if not isinstance(component, str) or not _SAFE_COMPONENT.fullmatch(component):
            raise ValueError(f"Ungültiger Dateinamenbestandteil: {component!r}")

    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    destination = RESULTS_DIRECTORY / f"{architecture}__{instance_id}__{run_id}.json"
    temporary = destination.with_suffix(".json.tmp")

    with _archive_lock():
        if destination.exists():
            raise FileExistsError(f"Lauf wurde bereits gespeichert: {destination}")
        # Validate destination collisions BEFORE changing a run's archive state.
        _archive_older_than(destination, dry_run=True)
        try:
            temporary.write_text(
                json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        operations = _archive_older_than(destination)
        if operations:
            print(f"[ARCHIV] {len(operations)} ältere Ergebnisdatei(en) verschoben nach {ARCHIVE_DIRECTORY}")
    return destination



def archive_result(path: Path) -> Path:
    """Archive one result JSON after evaluation (including unresolved runs).

    Never overwrite another run and never archive an arbitrary path outside
    the top-level results directory. The original result stays put on error.
    """
    source = Path(path).resolve(strict=True)
    if source.parent != RESULTS_DIRECTORY.resolve() or source.suffix != ".json":
        raise ValueError(f"Ergebnisdatei liegt nicht direkt in results/: {source}")
    with _archive_lock():
        destination = ARCHIVE_DIRECTORY / source.name
        if destination.exists():
            raise FileExistsError(f"Archiv-Zieldatei existiert bereits: {destination}")
        source.rename(destination)
    return destination


def _run_time(path: Path) -> float:
    """Use agent-run timestamps, NOT file mtimes changed by official evaluation."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        timestamp = data.get("timestamp_utc")
        if isinstance(timestamp, str):
            return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
        candidate = data.get("run_id", "")
        if isinstance(candidate, str) and (m := _RUN_TIME.search(candidate)):
            return datetime.strptime(m.group(), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (json.JSONDecodeError, UnicodeError, ValueError, TypeError):
        pass
    if m := _RUN_TIME.search(path.name):
        return datetime.strptime(m.group(), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
    return path.stat().st_mtime


def archive_results_keep_latest(*, dry_run: bool = True) -> tuple[Path | None, list[tuple[Path, Path]]]:
    """One-time cleanup for already present result files."""
    with _archive_lock():
        results = list(RESULTS_DIRECTORY.glob("*.json"))
        if not results:
            return None, []
        latest = max(results, key=lambda path: (_run_time(path), path.name))
        operations = _archive_older_than(latest, dry_run=dry_run)
        return latest, operations


def load_results(directory: Path = RESULTS_DIRECTORY, *, include_archive: bool = False) -> list[dict[str, Any]]:
    """Read current result; include_archive=True enables full scientific analysis."""
    paths = sorted(directory.glob("*.json")) if directory.exists() else []
    if include_archive and directory == RESULTS_DIRECTORY:
        paths.extend(sorted(ARCHIVE_DIRECTORY.glob("*.json")))
    results: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            results.append(json.load(handle))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Alte Ergebnis-JSONs ins Archiv verschieben; neuester Agentenlauf bleibt erhalten")
    parser.add_argument("--apply", action="store_true", help="Ohne Option: nur Vorschau; mit Option: wirklich verschieben")
    args = parser.parse_args()
    latest, operations = archive_results_keep_latest(dry_run=not args.apply)
    if latest is None:
        print("Keine Ergebnisdateien gefunden.")
        return
    print(f"[BLEIBT] {latest}")
    for previous, destination in operations:
        print(f"[{'VERSCHOBEN' if args.apply else 'VORSCHAU'}] {previous.name} -> Archiv/{destination.name}")
    print(f"{'Verschoben' if args.apply else 'Zum Archivieren vorgesehen'}: {len(operations)} Datei(en)")


if __name__ == "__main__":
    main()
