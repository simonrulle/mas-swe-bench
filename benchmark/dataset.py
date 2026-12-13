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

"""Laden und Validieren von SWE-bench-Lite-Instanzen."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass

from datasets import load_dataset


DATASET_NAME = "princeton-nlp/SWE-bench_Lite"
VALID_SPLITS = ("dev", "test")

COMMIT_PATTERN = re.compile(r"^[0-9a-fA-F]{40}$")
REPO_PATTERN = re.compile(
    r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"
)


@dataclass(frozen=True)
class SWEBenchInstance:
    """Normalisierte, geprüfte SWE-bench-Aufgabe samt Metadaten und Issue-Text."""
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    version: str

    @classmethod
    def from_record(cls, record: dict) -> "SWEBenchInstance":
        """Erzeugt eine typisierte Instanz aus einem rohen Benchmark-Datensatz.

        Prüft Pflichtfelder wie Instanz-ID, Repository, Basis-Commit und Issue-Text,
        bevor die Felder für die Agentenausführung normalisiert werden."""
        required = (
            "instance_id",
            "repo",
            "base_commit",
            "problem_statement",
        )

        for field in required:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Ungültiges oder fehlendes Feld: {field}"
                )

        repo = record["repo"]
        commit = record["base_commit"]

        if not REPO_PATTERN.fullmatch(repo):
            raise ValueError(
                f"Ungültiger Repository-Name: {repo}"
            )

        if not COMMIT_PATTERN.fullmatch(commit):
            raise ValueError(
                f"Ungültiger Basis-Commit: {commit}"
            )

        return cls(
            instance_id=record["instance_id"],
            repo=repo,
            base_commit=commit,
            problem_statement=record["problem_statement"],
            version=str(record.get("version") or ""),
        )

    def to_agent_input(self) -> dict[str, str]:
        """Nur Informationen, die Agenten sehen dürfen."""
        return {
            "instance_id": self.instance_id,
            "repo": self.repo,
            "base_commit": self.base_commit,
            "problem_statement": self.problem_statement,
        }


def load_instances(
    split: str = "dev",
) -> list[SWEBenchInstance]:
    """Lädt und validiert SWE-bench-Lite-Instanzen des angegebenen Splits.

    Gibt normalisierte ``SWEBenchInstance``-Datensätze zurück und weist
    unzulässige Splits oder unvollständige Einträge zurück."""
    if split not in VALID_SPLITS:
        raise ValueError(
            f"Unbekannter Split: {split}"
        )

    dataset = load_dataset(
        DATASET_NAME,
        split=split,
    )

    instances = [
        SWEBenchInstance.from_record(record)
        for record in dataset
    ]

    identifiers = [
        instance.instance_id
        for instance in instances
    ]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError(
            "Datensatz enthält doppelte instance_id-Werte."
        )

    expected_count = 23 if split == "dev" else 300

    if len(instances) != expected_count:
        raise ValueError(
            f"Unerwartete Anzahl von Instanzen: "
            f"{len(instances)} statt {expected_count}"
        )

    return instances


def get_instance(
    instance_id: str,
    split: str = "dev",
) -> SWEBenchInstance:
    """Sucht eine Instanz anhand ihrer ID im gewählten Benchmark-Split.

    Löst einen ``ValueError`` aus, wenn die ID dort nicht vorhanden ist."""
    for instance in load_instances(split):
        if instance.instance_id == instance_id:
            return instance

    raise ValueError(
        f"Instanz nicht gefunden: {instance_id} "
        f"(Split: {split})"
    )


def main() -> None:
    """Stellt den Kommandozeileneinstieg zur Inspektion des Datensatzes bereit.

    Liest die gewählten CLI-Argumente, lädt den Split und gibt die angeforderten
    Instanzinformationen aus."""
    parser = argparse.ArgumentParser(
        description="SWE-bench-Lite-Datensatz prüfen"
    )

    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        default="dev",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--instance-id",
        default=None,
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit muss mindestens 1 sein")

    if args.instance_id:
        instance = get_instance(
            args.instance_id,
            args.split,
        )

        print(
            json.dumps(
                instance.to_agent_input(),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    instances = load_instances(args.split)

    print(f"Datensatz: {DATASET_NAME}")
    print(f"Split: {args.split}")
    print(f"Instanzen: {len(instances)}")

    print("\nErste Instanzen:")

    for instance in instances[:args.limit]:
        print(
            f"- {instance.instance_id} "
            f"({instance.repo})"
        )


if __name__ == "__main__":
    main()
