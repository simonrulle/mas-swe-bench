"""Eigene Issue-Reproduktion, strikt getrennt von offiziellen SWE-bench-Tests.

Nur vom Analysten VOR dem ersten Codeeingriff erzeugter Python-Code wird
im lokalen SWE-bench-Docker-Image ausgefuehrt. Die Datei lebt ausserhalb
von Git-Worktree und ist nach bestaetigtem Baseline-Fehlschlag unveraenderlich.
Weder test_patch, gold_patch noch FAIL_TO_PASS/PASS_TO_PASS werden gelesen.
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from core.docker_test_runner import get_test_config
from core.internal_test_service import internal_test_service
from benchmark.metrics import record_test

MAX_SCRIPT_CHARS = 12_000


@dataclass(frozen=True)
class ReproductionOutcome:
    status: str  # passed | failed | infrastructure_error | not_available
    exit_code: int | None
    output: str


def _paths(repository: str | Path) -> tuple[Path, Path, Path]:
    repo = Path(repository).resolve(strict=True)
    # Fuer SWE-bench-Instanzen ist 'repository' ein isolierter Worktree
    # unter einem nur fuer diesen Lauf angelegten Temporaerverzeichnis.
    if repo.name != "repository" or not repo.parent.name.startswith("mas-benchmark-"):
        raise ValueError("Issue-Reproduktion nur in isolierten MAS-Worktrees erlaubt")
    return repo, repo.parent / "mas_issue_reproduction.py", repo.parent / "mas_issue_reproduction.json"


def _digest(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def read_reproduction(repository: str | Path) -> dict | None:
    """Liest nur die agenteneigene Reproduktionsdatei, niemals Bewertungsdaten."""
    try:
        _, script_path, record_path = _paths(repository)
        if not script_path.exists() and not record_path.exists():
            return None
        if not script_path.is_file() or not record_path.is_file():
            raise RuntimeError("Reproduktionsdatei oder Metadaten fehlen")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        code = script_path.read_text(encoding="utf-8")
        if record.get("sha256") != _digest(code):
            raise RuntimeError("Reproduktionscode seit Baseline-Test veraendert")
        return {**record, "code": code}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        # Ein defekter Datensatz darf nicht stillschweigend ignoriert werden.
        raise RuntimeError(f"Reproduktionsdatei unlesbar: {exc}") from exc


def _run_container(
    repository: Path,
    script_path: Path,
    instance_id: str,
    *,
    timeout: int = 120,
) -> ReproductionOutcome:
    config = get_test_config(instance_id)
    if config is None:
        return ReproductionOutcome("infrastructure_error", None, "Kein freigegebenes internes Docker-Testprofil")

    # Skript und Quellcode werden ausschließlich readonly eingebunden; der
    # Container sieht keine Host-Keys und besitzt keinen Netzwerkzugriff.
    script = (
        "set -eu\n"
        "mkdir -p /tmp/agent-worktree\n"
        "cp -a --no-preserve=ownership /agent-source/. /tmp/agent-worktree/\n"
        "cd /tmp/agent-worktree\n"
        "export PYTHONPATH=/tmp/agent-worktree/src:/tmp/agent-worktree\n"
        "python /agent-reproduction.py\n"
    )
    name = f"mas-reproduction-{uuid.uuid4().hex[:12]}"
    record_test()
    try:
        with internal_test_service(config) as service:
            cmd = [
                "docker", "run", "--rm", "--name", name,
                *service.docker_args,
                "--memory", "4g", "--cpus", "2", "--pids-limit", "256",
                "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
                "--mount", f"type=bind,src={repository},dst=/agent-source,readonly",
                "--mount", f"type=bind,src={script_path},dst=/agent-reproduction.py,readonly",
                "--workdir", "/agent-source", "--entrypoint", "/bin/bash",
                config["image"], "-lc", service.ready_script + script,
            ]
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True,
                                    timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                try:
                    subprocess.run(["docker", "rm", "-f", name],
                                   capture_output=True, timeout=30, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                return ReproductionOutcome("infrastructure_error", None, f"Reproduktionslauf nach {timeout}s beendet")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return ReproductionOutcome("infrastructure_error", None, f"Testdienst-/Docker-Fehler: {exc}")

    output = (cp.stdout + "\n" + cp.stderr).strip()[-6500:]
    if cp.returncode == 0:
        return ReproductionOutcome("passed", 0, output)
    if cp.returncode in (70, 125, 126, 127, 137):
        return ReproductionOutcome("infrastructure_error", cp.returncode, output)
    return ReproductionOutcome("failed", cp.returncode, output)


def submit_reproduction(
    repository: str | Path,
    instance_id: str,
    code: str,
) -> str:
    """Vom Analysten entworfenen Reproduktionsfall auf der Baseline pruefen.

    Nur wenn der Test auf dem UNVERAENDERTEN Stand fehlschlaegt, wird er
    unveraenderlich hinterlegt. Ein Baseline-Fehlschlag ist noch KEIN Beweis,
    dass die Assertion inhaltlich korrekt zum Issue passt.
    """
    try:
        repo, script_path, record_path = _paths(repository)
        if read_reproduction(repo):
            return "ALREADY_CONFIRMED: Ein auf der Baseline fehlgeschlagener Reproduktionsfall ist bereits eingefroren."
        if not isinstance(code, str) or not code.strip() or len(code) > MAX_SCRIPT_CHARS or "\x00" in code:
            return "ERROR: Reproduktionscode leer, ungueltig oder zu lang"
        ast.parse(code, filename="mas_issue_reproduction.py", mode="exec")
        # Verhindert Test-Erzeugung NACH der ersten Produktionscodeaenderung.
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=repo, timeout=20, check=False)
        if clean.returncode != 0:
            return "ERROR: Reproduktion darf nur auf unveraendertem Basis-Commit definiert werden"
        config = get_test_config(instance_id)
        if config is None:
            return "ERROR: Fuer diese Instanz existiert kein lokales Testprofil"
        # Temporaere Testdatei ausserhalb des Repositories; nicht in Git-Patch.
        candidate = repo.parent / f"mas-repro-candidate-{uuid.uuid4().hex[:8]}.py"
        try:
            candidate.write_text(code, encoding="utf-8")
            outcome = _run_container(repo, candidate, instance_id)
        finally:
            candidate.unlink(missing_ok=True)
        if outcome.status == "infrastructure_error":
            return "ERROR: Reproduktionsumgebung fehlgeschlagen:\n" + outcome.output[:2500]
        if outcome.status == "passed":
            return (
                "NOT_REPRODUCED: Eigenes Skript besteht bereits auf dem Basis-Commit. "
                "Erstelle einen auf das Issue bezogenen Test, der vorher fehlschlaegt.\n"
                + outcome.output[:2000]
            )
        # Baseline-Negativergebnis: Datei einfrieren, Hash protokollieren.
        script_path.write_text(code, encoding="utf-8")
        record = {
            "source": "agent_generated_from_issue",
            "baseline_status": "failed",
            "baseline_exit_code": outcome.exit_code,
            "baseline_output": outcome.output[:4000],
            "sha256": _digest(code),
        }
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return (
            "BASELINE_FAILED_AND_FROZEN: Reproduktionsskript ist eingefroren. "
            "Es schlug vor der Reparatur fehl. Ueberpruefe, ob der Fehler "
            "tatsaechlich die Issue-Anforderung trifft; ein beliebiger Fehler reicht nicht.\n"
            + outcome.output[:2500]
        )
    except (SyntaxError, OSError, subprocess.TimeoutExpired, ValueError, RuntimeError) as exc:
        return f"ERROR: Reproduktionsfall konnte nicht geprueft werden: {type(exc).__name__}: {exc}"


def run_confirmed_reproduction(repository: str | Path, instance_id: str) -> ReproductionOutcome:
    """Fuehrt denselben eingefrorenen Test gegen den aktuellen Patch aus."""
    record = read_reproduction(repository)
    if record is None:
        return ReproductionOutcome("not_available", None, "Kein auf der Baseline bestaetigter Reproduktionsfall")
    repo, script_path, _ = _paths(repository)
    return _run_container(repo, script_path, instance_id)
