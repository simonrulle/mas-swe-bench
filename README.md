# Vergleich von Multi-Agenten-Architekturen zur automatisierten Code-Reparatur

Dieses Projekt untersucht im Rahmen einer Masterarbeit, wie sich **sequenzielle**, **zyklische** und **hierarchische** Multi-Agenten-Systeme (MAS) bei der automatisierten Reparatur von Python-Projekten unterscheiden.

Alle drei Architekturen bearbeiten Aufgaben aus **SWE-bench Lite**. Sie verwenden dasselbe Sprachmodell und dieselben grundlegenden Agentenwerkzeuge. Untersucht werden **Reparaturerfolg, Tokenverbrauch, Anzahl der Modellaufrufe und Bearbeitungsdauer**. Ein ergänzendes Kommunikationsprotokoll macht die Abläufe zwischen den Agenten nachvollziehbar.

> **Projektstatus:** Die Hauptuntersuchung wird **manuell mit einzelnen Durchläufen** durchgeführt; es gibt keinen automatischen Batch-Start.

## 1. Architekturen

| Architektur | Ablauf | Besonderheit |
| --- | --- | --- |
| **Sequenziell** (`sequential`) | Analyst → Coder → Tester-Agent | Ein festgelegter Durchlauf ohne Rücksprung zum Coder |
| **Zyklisch** (`cyclic`) | Analyst → (Coder → Tester-Agent)* | Der Tester-Agent kann eine weitere Überarbeitung durch den Coder verlangen |
| **Hierarchisch** (`supervisor`) | Supervisor → ausgewählter Agent → Supervisor | Ein LLM-basierter Supervisor wählt den nächsten Agenten und entscheidet über den Abschluss |

Die Aufgaben der beteiligten Rollen sind:

- **Analyst:** Analysiert die Issue-Beschreibung und untersucht den Quellcode.
- **Coder:** Erstellt und überarbeitet den Code-Patch.
- **Tester-Agent:** Generiert bis zu drei Verhaltenstests, führt diese auf dem ursprünglichen und dem modifizierten Code in Docker aus und bewertet den Patch LLM-basiert.
- **Supervisor (hierarchisch):** Koordiniert die Bearbeitungsreihenfolge und entscheidet über weitere Schritte.

Die Orchestrierung erfolgt **lokal mit Python und LangGraph**. Die OpenAI API liefert einzelne Modellantworten; sie stellt kein vorgefertigtes Multi-Agenten-System bereit.

## 2. Versuchsaufbau

| Parameter | Festlegung |
| --- | --- |
| Datensatz | SWE-bench Lite |
| Vorstudie | `dev`-Split |
| Hauptuntersuchung | 90 ausgewählte Aufgaben aus dem `test`-Split, verteilt auf 12 Repositories |
| Geplante Hauptdurchläufe | 90 Aufgaben × 3 Architekturen = **270 Einzelläufe** |
| Standardmodell | `gpt-6.2-sol` |
| Reasoning Effort | `medium` |
| Tokenbudget | 1.000.000 Eingabe- und Ausgabetokens zusammen pro Durchlauf |
| Ausführungsgrenzen | Max. 10 Coder-Versuche, 6 Analystenaufrufe, 48 Supervisor-Schritte; je Agentenaufruf 40 Modellrunden und 120 Werkzeugaufrufe |
| Steuerung | Eigene LangGraph-Implementierung |
| Offizielle Erfolgsbewertung | Unabhängiger SWE-bench-Harness **nach** dem Agentenlauf |

Die verbindliche Auswahl der 90 Aufgaben liegt in:

```text
benchmark/selected_swebench_lite_instances.txt
```

**Wichtig für die Vergleichbarkeit:** Die Architekturen verwenden dieselbe Modellkonfiguration und dieselben grundlegenden Werkzeuge. Unterschiede durch wiederholte Agentenaufrufe, Tests und Koordination sind Teil des Untersuchungsgegenstands.

## 3. Voraussetzungen und Einrichtung

Die bisher getestete Entwicklungsumgebung verwendet **WSL/Ubuntu unter Windows**, **Docker Desktop mit WSL-Integration** sowie zwei getrennte Python-Umgebungen:

- `.venv-wsl` – Python **3.14.4** für Agenten, LangGraph und Benchmark-Runner.
- `.venv-swebench` – Python **3.12.16** für den offiziellen SWE-bench-Harness.

Weitere Voraussetzungen sind Git, ein erreichbarer Docker-Daemon, Zugriff auf die benötigten Repositories und Docker-Images sowie ein gültiger OpenAI-API-Schlüssel. Die erforderlichen Pakete und ihre zum Prüfzeitpunkt verwendeten Versionen sind hier dokumentiert:

```text
experiment_snapshot/requirements-agent.txt
experiment_snapshot/requirements-harness.txt
```

Die folgenden Befehle werden **im Projektverzeichnis** ausgeführt. Für eine bereits eingerichtete Umgebung genügt die Aktivierung:

```bash
source .venv-wsl/bin/activate
```

Für eine Neuinstallation kann die Agentenumgebung mit passenden Python-3.14-Versionen und den dokumentierten Paketen eingerichtet werden:

```bash
python3.14 -m venv .venv-wsl
.venv-wsl/bin/python -m pip install -r experiment_snapshot/requirements-agent.txt
```

Die separate `.venv-swebench`-Umgebung muss ebenfalls mit den dokumentierten Harness-Abhängigkeiten eingerichtet sein. Der Runner erwartet standardmäßig den Interpreter unter `.venv-swebench/bin/python`. Abhängigkeiten der historischen Zielprojekte werden in deren jeweiligen Docker-Testumgebungen bereitgestellt und **nicht** in der Agentenumgebung installiert.

### API-Schlüssel

Im Projektverzeichnis eine lokale Datei `.env` anlegen:

```dotenv
OPENAI_API_KEY=dein_api_schluessel
```

Die Datei `.env` darf **nicht** versioniert oder veröffentlicht werden. Optional unterstützt die Implementierung die Umgebungsvariablen `MODEL_NAME` und `MODEL_REASONING_EFFORT`. Für die wissenschaftliche Hauptuntersuchung sollten Modell und Reasoning-Einstellung jedoch **nicht zwischen den Durchläufen verändert werden**.

### Vorbereitung prüfen – ohne Agentenlauf

```bash
# Auswahl der 90 Aufgaben gegen den Test-Split prüfen
.venv-wsl/bin/python -m benchmark.test_preflight --check-dataset

# Python-Dateien auf Syntaxfehler prüfen
.venv-wsl/bin/python -m compileall -q architectures core benchmark

# Offline-Tests ausführen
.venv-wsl/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Die Vorprüfung startet keine Modellaufrufe. Der Datensatzabgleich kann jedoch Netzwerkzugriffe auf Hugging Face verursachen.

## 4. Einen Benchmark-Durchlauf starten

**Jeder Durchlauf wird einzeln und bewusst manuell gestartet.** Der reguläre Befehl lautet:

```bash
.venv-wsl/bin/python -m benchmark.runner \
  --instance-id <INSTANCE_ID> \
  --architecture <ARCHITEKTUR> \
  --split <dev|test>
```

Die Platzhalter sind durch eine konkrete Instanz-ID und einen der Architekturwerte `sequential`, `cyclic` oder `supervisor` zu ersetzen.

Beispiel für einen **Entwicklungslauf**, der **nicht** zur Hauptuntersuchung zählt:

```bash
.venv-wsl/bin/python -m benchmark.runner \
  --instance-id marshmallow-code__marshmallow-1359 \
  --architecture sequential \
  --split dev
```

Für die Hauptuntersuchung wird stattdessen eine ID aus `benchmark/selected_swebench_lite_instances.txt` mit `--split test` und `--require-review-image` verwendet. Die Durchführung verursacht OpenAI-API-Kosten und Docker-Rechenaufwand.

`--split` kann auch entfallen; dann wird der Split automatisch ermittelt. Für eine eindeutig dokumentierte Datenerhebung empfiehlt sich die explizite Angabe.

Weitere Optionen:

```bash
.venv-wsl/bin/python -m benchmark.runner --help
```

Unter anderem gibt es `--max-total-tokens` (Standard: `1000000`) und `--no-official-evaluation` (**nur für Entwicklung**). Ohne abschließende offizielle Bewertung gilt ein Lauf nicht als vollständig auswertbarer Hauptdurchlauf.

### Ablauf eines Einzellaufs

1. **Repository vorbereiten:** Der Runner stellt den Quellcode bereit und erstellt einen isolierten temporären Git-Worktree auf dem von SWE-bench angegebenen `base_commit`.
2. **Testumgebung prüfen:** Das historische Docker-Image für die internen Verhaltenstests wird geprüft.
3. **Agenten ausführen:** Die gewählte Architektur analysiert das Issue, erstellt den Patch und lässt den Tester-Agenten selbst generierte Verhaltenstests auf Baseline und Kandidat ausführen sowie den Patch bewerten.
4. **Ergebnis sichern:** Der finale Patch, Metriken und das Kommunikationsprotokoll werden als JSON gespeichert.
5. **Unabhängig bewerten:** Erst nach dem Agentenlauf prüft der offizielle SWE-bench-Harness den Patch in einer separaten Auswertungsphase.
6. **Archivieren:** Vollständig offiziell bewertete Ergebnisse werden automatisch ins passende Archiv verschoben.

Der Agent bekommt **weder den offiziellen `test_patch` noch die offiziellen `FAIL_TO_PASS`-/`PASS_TO_PASS`-Angaben oder eine Referenzlösung** zu sehen. Der offizielle Harness liefert das verbindliche Erfolgskriterium, nicht die internen Tests.

### Warum Docker?

Docker stellt isolierte Laufzeitumgebungen für die unterschiedlichen historischen Python-Projekte bereit. Dadurch müssen deren Paketversionen nicht in der lokalen Agentenumgebung installiert werden. Die internen Tests werden möglichst ohne Internetzugriff innerhalb der Testcontainer ausgeführt. Ungültige generierte Tests werden von Infrastrukturfehlern unterschieden und **nicht** als bestanden gewertet.

## 5. Ergebnisse und Kommunikationsprotokoll

Jeder Einzellauf erzeugt eine JSON-Datei. Die Verzeichnisse haben unterschiedliche Aufgaben:

```text
results/
├── Archiv/
│   ├── <instanz>_<architektur>/        # Hauptuntersuchung (test)
│   │   ├── <architektur>__<instanz>__<lauf-id>.json
│   │   ├── swebench_instance_report.json
│   │   └── swebench_summary.json
│   └── Vorstudie/<instanz>_<architektur>/  # Entwicklung (dev)
└── <architektur>__<instanz>__<lauf-id>.json  # Nicht vollständig bewerteter Lauf
```

- **Offiziell bewertet (`True` oder `False`):** Die Ergebnisdatei wird mit zwei SWE-bench-Berichten im passenden Archivordner abgelegt. Ein offizieller Misserfolg (`False`) ist ein gültiges Versuchsergebnis.
- **Nicht vollständig bewertet (`null`):** Die Datei verbleibt zur Klärung im Hauptordner `results/`. Sie wird nicht fälschlich als erfolgreicher oder erfolgloser Versuch gezählt.
- **Schutz vor Duplikaten:** Vor einem Hauptdurchlauf wird geprüft, ob diese Kombination aus Instanz und Architektur bereits durchgeführt wurde oder ein ungeklärter Ergebnisstand existiert. Vorhandene Ergebnisdateien werden nicht überschrieben.

Nach Abschluss der Hauptuntersuchung sollen unter `results/Archiv/` **270 Laufordner mit jeweils drei JSON-Dateien** liegen, sofern alle Kombinationen einmal gültig bewertet wurden. Die Vorstudie liegt separat unter `Vorstudie/`.

### Vier zentrale Kennzahlen

| JSON-Feld | Bedeutung |
| --- | --- |
| `evaluation.swe_bench_resolved` / `metrics.repair_success` | Offizieller binärer Reparaturerfolg (`true` oder `false`) |
| `metrics.total_tokens` | Verbrauchte Eingabe- und Ausgabetokens aller erfassten Modellantworten |
| `metrics.model_calls` | Anzahl abgeschlossener Modellantworten mit Nutzungsdaten |
| `metrics.duration_seconds` | Verstrichene **Agentenbearbeitungsdauer** einschließlich API-Wartezeit und interner Tests |

**Abgrenzung der Zeitmessung:** `metrics.duration_seconds` umfasst die LangGraph-Ausführung, nicht die vorgelagerte Repository-/Docker-Vorbereitung und nicht den anschließenden offiziellen SWE-bench-Harness. `metrics.agent_duration_seconds` ist dagegen die **Python-Prozess-CPU-Zeit** und **nicht** die für den Architekturvergleich verwendete Bearbeitungsdauer.

Die Tokenobergrenze wird nach einer erhaltenen Modellantwort geprüft. Deshalb kann der letzte Aufruf das Limit geringfügig überschreiten. Interne API-Wiederholungen ohne abgeschlossene Modellantwort werden von `model_calls` nicht zwingend separat erfasst.

### Agentenkommunikation

Das zusätzliche Protokoll befindet sich **innerhalb derselben JSON-Datei**:

```text
communication_log.events
```

Für jedes abgeschlossene LangGraph-Knotenereignis werden beispielsweise die Reihenfolge, ein relativer Zeitwert, die Agentenrolle und rollenabhängig folgende Informationen gespeichert:

- Analyst/Coder: gekürzte Abschlussantworten, aufgerufene Werkzeuge, gegebenenfalls Reparaturversuch.
- Tester-Agent (`reviewer`): Generierte Tests, Teststatus sowie Annahme oder Überarbeitungsbedarf mit Begründung.
- Supervisor: Entscheidung über den nächsten Agenten und deren Begründung.

Das Protokoll erfasst **keine vollständigen Modelltranskripte oder internen Gedankengänge**. Es ist passiv, benötigt keine zusätzlichen LLM-Aufrufe und dient der ergänzenden qualitativen Analyse.

Die Ereignisanzahl eines einzelnen Entwicklungslaufs kann etwa bei der sequenziellen Architektur **drei** betragen (`analyst`, `coder`, `reviewer`); bei den anderen Architekturen können durch zusätzliche Entscheidungen und Rückkopplungen mehr Ereignisse entstehen.

## 6. Projektstruktur

```text
architectures/         # LangGraph-Definitionen der drei Architekturen
benchmark/             # Datensatz, Einzel-Runner, Metriken, Evaluation, Protokollierung
core/                  # Gemeinsame Agenten, Werkzeuge, Tests und Modellkonfiguration
tests/                 # Automatisierte Offline-Tests
experiment_snapshot/   # Dokumentierte Python-Paketversionen
workspace_repos/cache/ # Automatisch heruntergeladene Repository-Caches (lokal)
logs/                  # Interne Test- und SWE-bench-Harness-Protokolle (lokal)
evaluation_predictions/ # Vorhersagedateien für den offiziellen Harness
results/               # JSON-Ergebnisse und Archiv
```

Wichtige Einstiegspunkte:

- `benchmark/runner.py` – einzelner vollständiger Benchmark-Durchlauf.
- `benchmark/evaluate_patch.py` – eigenständige offizielle Abschlussbewertung.
- `benchmark/test_preflight.py` – lesende Prüfung der Aufgabenauswahl und Infrastruktur.
- `benchmark/communication.py` und `benchmark/terminal.py` – Kommunikationsprotokoll und Terminalausgabe.
- `benchmark/metrics.py` – Token-, Aufruf- und Werkzeugmetriken.
- `core/model_config.py` – gemeinsame Modellkonfiguration.
- `core/reviewer.py`, `core/review_test_planner.py` und `core/review_test_runner.py` – Tester-Agent und interne Docker-Tests.

## 7. Wissenschaftliche Hinweise und Reproduzierbarkeit

- **Gleiche Ausgangsbasis:** Jede Aufgabe wird auf dem zugehörigen `base_commit` bearbeitet; temporäre Worktrees verhindern die unbeabsichtigte Übernahme vorheriger Codeänderungen.
- **Gleiche Grundbedingungen:** Für die drei Architekturen werden identische Modell- und Werkzeugkonfigurationen verwendet. Unterschiedlich häufige Aufrufe und Iterationen sind Teil des Architekturvergleichs.
- **Trennung von Feedback und Bewertung:** Interne Tests unterstützen den Reparaturprozess. Der offizielle SWE-bench-Harness entscheidet ausschließlich nach Abschluss über den Reparaturerfolg.
- **Unvollständige Durchläufe:** Technische Fehler oder fehlende offizielle Bewertungen müssen separat gekennzeichnet werden und dürfen nicht automatisch als `resolved = false` interpretiert werden.
- **Reproduzierbare Konfiguration:** Vor Beginn der Hauptuntersuchung die gewählte Instanzliste, den Git-Commit des Projekts, die Paketversionen, die Modellkonfiguration und die verwendeten Docker-Images festhalten. In der Implementierung werden Docker-Images teilweise über `:latest` adressiert; ihre konkreten Image-IDs sollten für Vergleiche kontrolliert werden.
- **Keine automatische Serienausführung:** Jeder der 270 geplanten Hauptdurchläufe wird einzeln gestartet und einzeln archiviert.

## 8. Weiterführende Informationen

- [SWE-bench – offizielles Repository](https://github.com/SWE-bench/SWE-bench)
- [SWE-bench Lite – Datensatz](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [Docker](https://docs.docker.com/)

---

**Hinweis:** Die Durchführung der Hauptuntersuchung und die wissenschaftliche Interpretation ihrer Ergebnisse sind von den hier dokumentierten technischen Vorbereitungs- und Entwicklungstests zu unterscheiden.
