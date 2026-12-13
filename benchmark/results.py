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

"""Store each run safely; archive the three JSON reports as one bundle.

The benchmark JSON remains in results/ until the independent SWE-bench
harness has finished, or a completed attempt has no patch to submit. An
official evaluation is archived with its two harness reports; a no-patch
attempt is archived as one JSON without fictional official reports.
Incomplete runs remain in results/. Dev archives stay under Vorstudie/.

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
import shutil
import tempfile
from pathlib import Path
import re
from typing import Any, Iterator

from benchmark.communication import official_result_complete, no_patch_result_complete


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


# Ergebnisse werden für abgebrochene und reguläre Läufe identisch
# persistiert, damit Ressourcenwerte nicht selektiv verloren gehen.
def save_result(result: dict[str, Any]) -> Path:
    """Write one atomic JSON without moving older or incomplete results."""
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
        try:
            temporary.write_text(
                json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination



def archive_result(path: Path, *, dev: bool = False) -> Path:
    """Archive an evaluated result (three JSONs) or no-patch failure (one JSON).

    The bundle directory is named ``<instance_id>_<architecture>`` for the
    first run; repeat dev runs get a ``__<run_id>`` suffix. Preparation uses
    a temporary directory. If a report is absent or invalid, the benchmark
    JSON stays in results/ and nothing is archived.
    """
    source = Path(path).resolve(strict=True)
    if source.parent != RESULTS_DIRECTORY.resolve() or source.suffix != ".json":
        raise ValueError(f"Ergebnisdatei liegt nicht direkt in results/: {source}")

    result = json.loads(source.read_text(encoding="utf-8"))
    arch = result.get("architecture")
    instance_id = result.get("instance_id")
    run_id = result.get("run_id")
    for component in (arch, instance_id, run_id):
        if not isinstance(component, str) or not _SAFE_COMPONENT.fullmatch(component):
            raise ValueError(f"Ungültiger Archivnamenbestandteil: {component!r}")
    evaluation = result.get("evaluation") or {}
    if no_patch_result_complete(result):
        return _archive_no_patch_result(source, result, dev=dev)
    if not official_result_complete(result):
        raise ValueError("Nur offiziell evaluierte Läufe oder klassifizierte No-Patch-Versuche archivieren")

    eval_id = evaluation.get("official_run_id")
    if not isinstance(eval_id, str) or not _SAFE_COMPONENT.fullmatch(eval_id):
        raise ValueError("Offizielle SWE-bench-Lauf-ID fehlt oder ist ungültig")
    model = result.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("Modellname für den SWE-bench-Bericht fehlt")
    model_name = f"mas_{arch}_{model}".replace("/", "__")
    if not _SAFE_COMPONENT.fullmatch(model_name):
        raise ValueError(f"Ungültiger Modellname im SWE-bench-Bericht: {model_name}")

    project_root = RESULTS_DIRECTORY.resolve().parent
    expected_instance_report = (
        project_root / "logs" / "run_evaluation" / eval_id /
        model_name / instance_id / "report.json"
    ).resolve()
    original_report = evaluation.get("official_report_path")
    if not isinstance(original_report, str) or not original_report:
        raise ValueError("Pfad zum offiziellen SWE-bench-Instanzbericht fehlt")
    source_instance_report = (project_root / original_report).resolve()
    if source_instance_report != expected_instance_report:
        raise ValueError("Offizieller Instanzbericht gehört nicht zum aktuellen Lauf")

    # SWE-bench writes this additional aggregate JSON to the project root.
    source_summary = (project_root / f"{model_name}.{eval_id}.json").resolve()
    for document in (source_instance_report, source_summary):
        if not document.is_file():
            raise FileNotFoundError(
                f"SWE-bench-Bericht fehlt; keine Archivierung ohne drei JSON-Dateien: {document}"
            )
    instance_report = json.loads(source_instance_report.read_text(encoding="utf-8"))
    if instance_report.get(instance_id, {}).get("resolved") is not evaluation["swe_bench_resolved"]:
        raise ValueError("Reparaturerfolg im Instanzbericht weicht von der Benchmark-JSON ab")
    summary = json.loads(source_summary.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("SWE-bench-Gesamtbericht ist keine JSON-Objektstruktur")

    with _archive_lock():
        target_root = ARCHIVE_DIRECTORY / "Vorstudie" if dev else ARCHIVE_DIRECTORY
        target_root.mkdir(parents=True, exist_ok=True)
        basename = f"{instance_id}_{arch}"
        target_dir = target_root / basename
        if target_dir.exists():
            target_dir = target_root / f"{basename}__{run_id}"
        if target_dir.exists():
            raise FileExistsError(f"Archivordner existiert bereits: {target_dir}")

        archived_result = target_dir / source.name
        archived_report = target_dir / "swebench_instance_report.json"
        archived_summary = target_dir / "swebench_summary.json"
        # Update paths in the benchmark JSON so they remain valid AFTER moving.
        updated = dict(result)
        updated_evaluation = dict(evaluation)
        updated_evaluation["official_report_path"] = str(
            archived_report.relative_to(project_root)
        )
        updated_evaluation["official_summary_path"] = str(
            archived_summary.relative_to(project_root)
        )
        updated["evaluation"] = updated_evaluation

        staging = Path(tempfile.mkdtemp(prefix=f".{basename}.staging-", dir=target_root))
        committed = False
        try:
            shutil.copy2(source_instance_report, staging / archived_report.name)
            shutil.copy2(source_summary, staging / archived_summary.name)
            (staging / source.name).write_text(
                json.dumps(updated, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            # The destination directory appears only after all three files
            # have been written successfully.
            staging.rename(target_dir)
            committed = True
        finally:
            if not committed:
                shutil.rmtree(staging, ignore_errors=True)

        for old_path in (source, source_instance_report, source_summary):
            try:
                old_path.unlink()
            except OSError as exc:
                # The complete archive bundle already exists. Retain the
                # originals rather than risking the newly archived evidence.
                print(f"[ARCHIV] Hinweis: Quelldatei konnte nicht entfernt werden: {old_path} ({exc})")
    return archived_result



def _archive_no_patch_result(source: Path, result: dict[str, Any], *, dev: bool) -> Path:
    """Ein JSON archivieren, ohne fiktive offizielle SWE-bench-Berichte.

    Die Zielordner folgen demselben Schema wie das reguläre Dreier-Archiv.
    Bei einer zweiten Datei für dieselbe Kombination bleibt der alte Stand
    unangetastet; es wird kein Ergebnis überschrieben.
    """
    if not no_patch_result_complete(result):
        raise ValueError("Kein vollständig klassifizierter No-Patch-Versuch")
    instance_id = result["instance_id"]
    arch = result["architecture"]
    run_id = result["run_id"]
    with _archive_lock():
        target_root = ARCHIVE_DIRECTORY / "Vorstudie" if dev else ARCHIVE_DIRECTORY
        target_root.mkdir(parents=True, exist_ok=True)
        basename = f"{instance_id}_{arch}"
        target_dir = target_root / basename
        if target_dir.exists():
            target_dir = target_root / f"{basename}__{run_id}"
        if target_dir.exists():
            raise FileExistsError(f"Archivordner existiert bereits: {target_dir}")
        staging = Path(tempfile.mkdtemp(prefix=f".{basename}.staging-", dir=target_root))
        committed = False
        try:
            shutil.copy2(source, staging / source.name)
            staging.rename(target_dir)
            committed = True
        finally:
            if not committed:
                shutil.rmtree(staging, ignore_errors=True)
        try:
            source.unlink()
        except OSError as exc:
            print(f"[ARCHIV] Hinweis: Quelldatei konnte nicht entfernt werden: {source} ({exc})")
    return target_dir / source.name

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


def load_results(directory: Path | None = None, *, include_archive: bool = False) -> list[dict[str, Any]]:
    """Read current result; include_archive=True adds main-study archives."""
    if directory is None:
        directory = RESULTS_DIRECTORY
    paths = sorted(directory.glob("*.json")) if directory.exists() else []
    if include_archive and directory == RESULTS_DIRECTORY and ARCHIVE_DIRECTORY.exists():
        # Legacy flat archives plus new per-run folders (main study only).
        # Ignore Vorstudie and both official SWE-bench JSON reports.
        for architecture in ("sequential", "cyclic", "supervisor"):
            pattern = f"{architecture}__*.json"
            paths.extend(sorted(ARCHIVE_DIRECTORY.glob(pattern)))
            for folder in sorted(ARCHIVE_DIRECTORY.iterdir()):
                if folder.is_dir() and folder.name != "Vorstudie":
                    paths.extend(sorted(folder.glob(pattern)))
    results: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            results.append(json.load(handle))
    return results


def main() -> None:
    """Bietet das separate Kommandozeilenwerkzeug zur Archivierung älterer Resultate.

    Dieses Werkzeug wird nicht automatisch bei einem normalen Benchmarklauf
    aufgerufen; der Runner nutzt ``save_result`` und ``archive_result`` direkt."""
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
