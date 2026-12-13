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

"""Docker-Images für den internen Reviewer/Tester VOR der Agentenmessung prüfen/laden.

Beispiele:
  python -m benchmark.prepare_review_images --instance-id sqlfluff__sqlfluff-2419
  python -m benchmark.prepare_review_images --instance-id sqlfluff__sqlfluff-2419 --pull
  python -m benchmark.prepare_review_images --selection benchmark/selected_swebench_lite_instances.txt

Keine LLM-Aufrufe, keine SWE-bench-Evaluations- oder Testpatch-Daten.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from core.review_test_runner import check_image, image_name


def main() -> None:
    """Prüft oder beschafft die benötigten Docker-Images für interne Reviews.

    Verarbeitet die ausgewählten Instanzen und meldet Verfügbarkeit bzw.
    Vorbereitungsfehler der Testumgebung über die Kommandozeile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-id", action="append", default=[],
                        help="SWE-bench-Instanz; darf mehrfach angegeben werden")
    parser.add_argument("--selection", type=Path,
                        help="Textdatei mit Instanz-IDs (z.B. die 90 Hauptaufgaben)")
    parser.add_argument("--pull", action="store_true",
                        help="Fehlende historische Images explizit via docker pull laden")
    args = parser.parse_args()
    selected = list(args.instance_id)
    if args.selection:
        selected += [line.strip() for line in args.selection.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
    if not selected:
        parser.error("--instance-id oder --selection erforderlich")
    missing = []
    for instance in dict.fromkeys(selected):
        try:
            name = image_name(instance)
        except ValueError as exc:
            parser.error(str(exc))
        image, detail = check_image(instance)
        if image is not None:
            print(f"[OK] {instance}: {detail}")
            continue
        print(f"[FEHLT] {instance}: {name}")
        if args.pull:
            try:
                pulled = subprocess.run(["docker", "pull", name], timeout=1800, check=False)
                image, detail = check_image(instance) if pulled.returncode == 0 else (None, "pull_failed")
            except (OSError, subprocess.TimeoutExpired) as exc:
                image, detail = None, f"{type(exc).__name__}: {exc}"
            print(f"[{'OK' if image else 'FEHLER'}] {instance}: {detail}")
        if image is None:
            missing.append(instance)
    print(f"Images verfügbar: {len(set(selected)) - len(missing)}/{len(set(selected))}")
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
