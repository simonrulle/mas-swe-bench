"""Reguläre Repository-Tests in isolierten SWE-bench-Docker-Images.

Die Agenten erhalten weder test_patch noch gold_patch, noch werden
FAIL_TO_PASS/PASS_TO_PASS aus dem SWE-bench-Datensatz ausgelesen.
"""

from __future__ import annotations

import json
import re
import shlex
import uuid
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TestStatus = Literal["passed", "failed", "invalid_patch", "infrastructure_error"]

# Getestete/zu validierende lokale TESTAUSWAHLEN. Es werden bewusst NICHT
# die test_patch- oder FAIL_TO_PASS-Felder des SWE-bench-Datensatzes genutzt.
# SQLFluff: zuvor erfolgreich im Docker-Basistest validiert.
TEST_CONFIGS: dict[str, dict[str, str]] = {
    "sqlfluff__sqlfluff-1625": {
        "image": "swebench/sweb.eval.x86_64.sqlfluff_1776_sqlfluff-1625:latest",
        "tests": "test/cli/commands_test.py",
    },
}

# Repository-basierte Auswahl für Entwicklungsaufgaben. Weitere Profile werden
# erst aufgenommen, nachdem sie mit dem jeweiligen Basis-Commit getestet wurden.
REPOSITORY_TESTS: dict[str, str] = {
    "marshmallow-code/marshmallow": "tests",
}

_INSTANCE_ID = re.compile(r"^([\w.-]+)__([\w.-]+)-(\d+)$")


@dataclass(frozen=True)
class DockerTestResult:
    status: TestStatus
    exit_code: int | None
    output: str

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def get_test_config(instance_id: str) -> dict[str, str] | None:
    """Konfiguration ohne Zugriff auf SWE-bench-Bewertungsdaten ableiten."""
    explicit = TEST_CONFIGS.get(instance_id)
    if explicit is not None:
        return dict(explicit)
    match = _INSTANCE_ID.fullmatch(instance_id)
    if match is None:
        return None
    repository = f"{match.group(1)}/{match.group(2)}"
    tests = REPOSITORY_TESTS.get(repository)
    if not tests:
        return None
    # Öffentlich dokumentiertes offizielles Docker-Image-Namensschema.
    image_id = instance_id.replace("__", "_1776_").lower()
    return {
        "image": f"swebench/sweb.eval.x86_64.{image_id}:latest",
        "tests": tests,
    }


def ensure_docker_test_environment(instance_id: str, *, pull_timeout: int = 1800) -> dict[str, str]:
    """Prüft/lädt das benötigte Image VOR Beginn der Agenten-Zeitmessung.

    Baut keine Evaluation auf und startet keine offiziellen SWE-bench-Tests.
    Wirft bei fehlender oder nicht geprüfter lokaler Testkonfiguration einen Fehler.
    """
    config = get_test_config(instance_id)
    if config is None:
        raise RuntimeError(
            f"Keine freigegebene interne Testkonfiguration für {instance_id}. "
            "Die Architektur wird aus Sicherheitsgründen nicht gestartet."
        )
    image = config["image"]
    inspect_cmd = ["docker", "image", "inspect", "--format", "{{.Id}}", image]
    try:
        inspect = subprocess.run(inspect_cmd, capture_output=True, text=True, timeout=30, check=False)
        if inspect.returncode != 0:
            print(f"[DOCKER] Image fehlt lokal; lade automatisch: {image}", flush=True)
            pulled = subprocess.run(
                ["docker", "pull", image], capture_output=True, text=True,
                timeout=pull_timeout, check=False,
            )
            if pulled.returncode != 0:
                raise RuntimeError(
                    f"Docker-Image konnte nicht geladen werden: {image}\n"
                    + (pulled.stdout + "\n" + pulled.stderr).strip()[-2500:]
                )
            inspect = subprocess.run(inspect_cmd, capture_output=True, text=True, timeout=30, check=False)
        if inspect.returncode != 0 or not inspect.stdout.strip():
            raise RuntimeError(f"Docker-Image nicht prüfbar: {image}: {inspect.stderr.strip()}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Docker-Vorbereitung fehlgeschlagen: {exc}") from exc
    return {**config, "image_id": inspect.stdout.strip()}


def _changed_python_files(repository: Path) -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACMRT", "-z", "HEAD", "--"],
        cwd=repository, capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return [
        name.decode("utf-8", errors="surrogateescape")
        for name in result.stdout.split(b"\0")
        if name and name.endswith(b".py")
    ]


def run_docker_tests(
    repository: Path | str,
    instance_id: str,
    timeout: int = 300,
) -> DockerTestResult:
    config = get_test_config(instance_id)
    if config is None:
        return DockerTestResult(
            "infrastructure_error", None,
            f"Keine interne Docker-Testkonfiguration für {instance_id!r} vorhanden.",
        )
    repository = Path(repository).resolve()
    try:
        changed_files = _changed_python_files(repository)
    except (OSError, RuntimeError) as exc:
        return DockerTestResult("infrastructure_error", None, str(exc))

    syntax_check = '''import pathlib, sys
files = __import__("json").loads(sys.argv[1])
for filename in files:
    path = pathlib.Path(filename)
    try:
        compile(path.read_bytes(), str(path), "exec")
    except (SyntaxError, UnicodeError, OSError) as exc:
        print(f"INVALID_PATCH: {filename}: {type(exc).__name__}: {exc}", flush=True)
        sys.exit(42)
print(f"Syntaxprüfung bestanden: {len(files)} geänderte Python-Datei(en).", flush=True)
'''
    # Testet ausschließlich das Agenten-Worktree, nie das im Image vorhandene
    # /testbed. Dort kann die installierte editable Distribution verankert sein.
    script = (
        "set -e\n"
        "mkdir -p /tmp/agent-worktree\n"
        "cp -a /agent-source/. /tmp/agent-worktree/\n"
        "cd /tmp/agent-worktree\n"
        "rm -f .git\n"
        "export PYTHONPATH=/tmp/agent-worktree/src:/tmp/agent-worktree\n"
        f"python -c {shlex.quote(syntax_check)} {shlex.quote(json.dumps(changed_files))}\n"
        f"python -m pytest -q --maxfail=1 {shlex.quote(config['tests'])}\n"
    )
    container_name = f"mas-local-test-{uuid.uuid4().hex[:12]}"
    command = [
        "docker", "run", "--rm", "--name", container_name, "--network", "none", "--memory", "4g",
        "--cpus", "2", "--pids-limit", "256", "--security-opt", "no-new-privileges",
        "--mount", f"type=bind,src={repository},dst=/agent-source,readonly",
        "--workdir", "/agent-source", "--entrypoint", "/bin/bash",
        config["image"], "-lc", script,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        # Docker-CLI-Timeout stoppt Container nicht zwingend. Gezielt aufräumen.
        try:
            subprocess.run(["docker", "rm", "-f", container_name],
                           capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return DockerTestResult(
            "infrastructure_error", None,
            f"Docker-Testlauf nach {timeout} Sekunden abgebrochen.",
        )
    except OSError as exc:
        return DockerTestResult("infrastructure_error", None, str(exc))

    output = (result.stdout + "\n" + result.stderr).strip()[-20000:]
    if result.returncode == 42 and "INVALID_PATCH:" in output:
        status: TestStatus = "invalid_patch"
    elif result.returncode == 0:
        status = "passed"
    elif result.returncode == 1:
        status = "failed"
    else:
        status = "infrastructure_error"
    return DockerTestResult(status, result.returncode, output)
