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

"""Read-only-Vorprüfung der 90 gewählten SWE-bench-Lite-Aufgaben.

Es werden weder Modellaufrufe noch Testdurchläufe oder Docker-Builds gestartet.
Bewertungstests und Referenzlösungen werden weder geladen noch ausgegeben.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION = Path(__file__).with_name("selected_swebench_lite_instances.txt")
CACHE_ROOT = ROOT / "workspace_repos" / "cache"
INSTANCE_RE = re.compile(r"^([\w.-]+)__([\w.-]+)-(\d+)$")


def load_selection(path: Path = DEFAULT_SELECTION) -> list[str]:
    """Liest eine Instanzliste ein und prüft ihre grundlegende Eindeutigkeit.

    Leere Zeilen und Kommentare werden ignoriert."""
    lines = path.read_text(encoding="utf-8").splitlines()
    selected = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if not selected:
        raise ValueError(f"Keine Aufgaben in {path}")
    if len(selected) != len(set(selected)):
        raise ValueError("Auswahldatei enthält doppelte instance_id-Werte")
    invalid = [value for value in selected if not INSTANCE_RE.fullmatch(value)]
    if invalid:
        raise ValueError(f"Ungültige instance_id-Werte: {invalid[:5]}")
    return selected


def repository_from_id(instance_id: str) -> str:
    """Extrahiert den Repository-Bezeichner aus einer gültigen SWE-bench-Instanz-ID."""
    match = INSTANCE_RE.fullmatch(instance_id)
    if not match:
        raise ValueError(f"Ungültige instance_id: {instance_id}")
    return f"{match.group(1)}/{match.group(2)}"


def _docker_images() -> tuple[set[str] | None, str | None]:
    """Fragt die lokal vorhandenen Docker-Images für den Preflight ab.

    Liefert eine aussagekräftige Fehlerbeschreibung, falls Docker nicht antwortet."""
    try:
        result = subprocess.run(
            ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"Docker-Abfrage nicht möglich: {exc}"
    if result.returncode != 0:
        return None, f"Docker-Abfrage fehlgeschlagen: {result.stderr.strip()[:250]}"
    return set(result.stdout.splitlines()), None


def preflight(
    selected: list[str], *, check_dataset: bool = False, check_docker: bool = False
) -> dict[str, Any]:
    # Image aus der öffentlichen Instanz-ID ableiten; keine Benchmark-Testfelder.
    """Validiert die Auswahlliste und prüft auf Wunsch Datensatz und Docker.

    Erstellt einen strukturierten Bericht über die technischen Voraussetzungen."""
    from core.review_test_runner import image_name

    dataset_records: dict[str, Any] = {}
    if check_dataset:
        from benchmark.dataset import load_instances
        dataset_records = {r.instance_id: r for r in load_instances("test")}

    image_names, docker_error = _docker_images() if check_docker else (None, None)
    entries = []
    for instance_id in selected:
        repo = repository_from_id(instance_id)
        image = image_name(instance_id)
        rec = dataset_records.get(instance_id)
        cache = CACHE_ROOT / repo.replace("/", "__")
        # Cache-Zustand nur als Verzeichnisindikator: kein Klonen, kein Git-Fetch.
        cache_present = cache.is_dir()
        configured_image = image
        image_present = (configured_image in image_names) if (image_names is not None and configured_image) else None
        entries.append({
            "instance_id": instance_id,
            "repository": repo,
            "in_test_split": (instance_id in dataset_records) if check_dataset else None,
            "repository_matches_dataset": (rec.repo == repo) if rec else None,
            "repository_cache_present": cache_present,
            "review_image": image,
            "review_image_present": image_present,
        })
    report = {
        "selection_count": len(selected),
        "repository_count": len(set(r["repository"] for r in entries)),
        "repositories": dict(sorted(Counter(r["repository"] for r in entries).items())),
        "cached_repositories": len(set(r["repository"] for r in entries if r["repository_cache_present"])),
        "dataset_checked": check_dataset,
        "selected_not_in_test_split": [r["instance_id"] for r in entries if r["in_test_split"] is False],
        "dataset_repository_mismatches": [r["instance_id"] for r in entries if r["repository_matches_dataset"] is False],
        "docker_checked": check_docker,
        "docker_error": docker_error,
        "entries": entries,
    }
    return report


def main() -> None:
    """Bietet die Kommandozeile für Auswahl-, Metadaten- und Docker-Prüfungen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--instance-id", help="Optional: nur eine Aufgabe prüfen")
    parser.add_argument("--check-dataset", action="store_true", help="90 IDs im SWE-bench-Lite-Test-Split nachschlagen")
    parser.add_argument("--check-docker", action="store_true", help="Vorhandene Docker-Images prüfen (ohne Download)")
    parser.add_argument("--json-output", type=Path, help="Optionaler Prüfbericht; niemals im results/ Ordner benötigt")
    args = parser.parse_args()

    selected = load_selection(args.selection)
    if args.instance_id:
        if args.instance_id not in selected:
            parser.error(f"Aufgabe nicht in der Auswahl: {args.instance_id}")
        selected = [args.instance_id]

    report = preflight(selected, check_dataset=args.check_dataset, check_docker=args.check_docker)
    print(f"Auswahl: {report['selection_count']} Aufgabe(n), {report['repository_count']} Repositories")
    for repo, count in report["repositories"].items():
        print(f"  {repo}: {count}")
    print("Interne Reviewer-Tests: lokal vorhandene historische SWE-bench-Images erforderlich; "
          "fehlende Images führen zu einem ungeprüften statischen Review.")
    print(f"Bereits gecachte Repositories: {report['cached_repositories']}/{report['repository_count']}")
    if args.check_dataset:
        print("Im Test-Split fehlend:", report["selected_not_in_test_split"] or "keine")
        print("Abweichende Repository-Namen:", report["dataset_repository_mismatches"] or "keine")
    if args.check_docker:
        if report["docker_error"]:
            print("Docker:", report["docker_error"])
        else:
            confirmed = sum(r["review_image_present"] is True for r in report["entries"])
            print(f"Nach Konfiguration bestätigte Images: {confirmed}/{report['selection_count']}")
            print("Fehlende Images werden vorab geladen, nicht während der Agentenbearbeitung.")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Prüfbericht:", args.json_output)
    print("Hinweis: Diese Vorprüfung führt KEINE Tests durch und sagt nichts über den Reparaturerfolg aus.")


if __name__ == "__main__":
    main()
