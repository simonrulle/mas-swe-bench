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
import tempfile
from xml.etree.ElementTree import ParseError
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from core.internal_test_service import internal_test_service
from core.baseline_tests import case_results, compare_cases, format_comparison

TestStatus = Literal["passed", "failed", "invalid_patch", "infrastructure_error"]

# Getestete/zu validierende lokale TESTAUSWAHLEN. Es werden bewusst NICHT
# die test_patch- oder FAIL_TO_PASS-Felder des SWE-bench-Datensatzes genutzt.
# SQLFluff: zuvor erfolgreich im Docker-Basistest validiert.
TEST_CONFIGS: dict[str, dict[str, str]] = {
    "sqlfluff__sqlfluff-1625": {
        "image": "swebench/sweb.eval.x86_64.sqlfluff_1776_sqlfluff-1625:latest",
        "tests": "test/cli/commands_test.py",
    },
    # Bereits im Entwicklungs-Preflight auf dem Basis-Commit erfasst.
    "psf__requests-2317": {
        "image": "swebench/sweb.eval.x86_64.psf_1776_requests-2317:latest",
        "tests": "test_requests.py",
        "service": "httpbin",
    },
    "psf__requests-863": {
        "image": "swebench/sweb.eval.x86_64.psf_1776_requests-863:latest",
        "tests": "tests",
        "service": "httpbin",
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
    test_cases: dict[str, dict[str, str]] | None = None
    raw_status: TestStatus | None = None
    comparison: dict | None = None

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



def detect_repository_tests(repository: Path | str) -> str | None:
    """Choose one conventional *existing* pytest target from the base commit.

    This intentionally does not inspect SWE-bench test_patch, reference patches or
    expected evaluation tests. No implicit selection of arbitrary package roots.
    If nothing plausible exists, the repository test is optional, NOT passed.
    """
    repository = Path(repository).resolve()
    for name in ("tests", "test", "testing", "test_requests.py"):
        candidate = repository / name
        # Never follow test-directory symlinks pointing outside the worktree.
        if not candidate.resolve().is_relative_to(repository):
            continue
        if candidate.is_dir():
            # Ignore directories containing no Python tests.
            if next(candidate.rglob("test_*.py"), None) is not None:
                return name
        elif candidate.is_file() and candidate.suffix == ".py":
            return name
    files = sorted(repository.glob("test_*.py"))
    if len(files) == 1:
        return files[0].name
    return None


def configure_internal_tests(instance_id: str, repository: Path | str) -> dict[str, str]:
    """Register one reproducible per-instance test setup for this process.

    Explicitly configured instances retain their profiles. For new instances,
    detect a conventional repository test target, or fall back to issue-only
    checking. The official SWE-bench evaluation is never accessed here.
    """
    existing = get_test_config(instance_id)
    if existing is not None:
        return existing
    if not _INSTANCE_ID.fullmatch(instance_id):
        raise ValueError(f"Ungültige SWE-bench-Instanz-ID: {instance_id!r}")
    target = detect_repository_tests(repository)
    image_id = instance_id.replace("__", "_1776_").lower()
    config: dict[str, str] = {
        "image": f"swebench/sweb.eval.x86_64.{image_id}:latest",
        "tests": target or "",
    }
    # Historical Requests tests expect a local HTTP service; only an internal
    # Docker bridge is used, never general outbound Internet connectivity.
    if instance_id.startswith("psf__requests-"):
        config["service"] = "httpbin"
    TEST_CONFIGS[instance_id] = config
    return dict(config)


def ensure_docker_test_environment(instance_id: str, *, pull_timeout: int = 1800) -> dict[str, str]:
    """Prüft/lädt das benötigte Image VOR Beginn der Agenten-Zeitmessung.

    Baut keine Evaluation auf und startet keine offiziellen SWE-bench-Tests.
    Die Registrierung einer automatisch erkannten Testkonfiguration erfolgt
    vorher durch configure_internal_tests().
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
    baseline_record: dict | None = None,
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
        # Alle Testfälle sammeln, auch wenn auf der Baseline bereits ein Test
        # fehlschlägt. JUnit-XML wird in einem isolierten temporären Volume
        # gespeichert (nicht in den vom Agenten bearbeiteten Quellcode).
        f"python -m pytest -q -p no:cacheprovider -o junit_family=xunit2 "
        f"--junitxml=/agent-metadata/junit.xml {shlex.quote(config['tests'])}\n"
    )
    container_name = f"mas-local-test-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(prefix="mas-test-metadata-") as directory:
        metadata_path = Path(directory)
        # Docker-Images können Nicht-Root-Benutzer verwenden. Zugriff ist auf
        # das temporäre JUnit-Volume begrenzt; keinerlei Host-Quellcode schreibbar.
        metadata_path.chmod(0o777)
        try:
            with internal_test_service(config) as service:
                command = [
                    "docker", "run", "--rm", "--name", container_name,
                    *service.docker_args,
                    "--memory", "4g", "--cpus", "2", "--pids-limit", "256",
                    "--security-opt", "no-new-privileges",
                    "--mount", f"type=bind,src={repository},dst=/agent-source,readonly",
                    "--mount", f"type=bind,src={metadata_path},dst=/agent-metadata",
                    "--workdir", "/agent-source", "--entrypoint", "/bin/bash",
                    config["image"], "-lc", service.ready_script + script,
                ]
                try:
                    result = subprocess.run(
                        command, capture_output=True, text=True,
                        timeout=timeout, check=False,
                    )
                except subprocess.TimeoutExpired:
                    # CLI-Timeout beendet den Container nicht immer automatisch.
                    try:
                        subprocess.run(["docker", "rm", "-f", container_name],
                                       capture_output=True, timeout=30, check=False)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    return DockerTestResult(
                        "infrastructure_error", None,
                        f"Docker-Testlauf nach {timeout} Sekunden abgebrochen.",
                    )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return DockerTestResult("infrastructure_error", None, f"Testdienst-/Docker-Fehler: {exc}")

        output = (result.stdout + "\n" + result.stderr).strip()[-20000:]
        if result.returncode == 70 and "INFRA_HTTPBIN_NOT_READY" in output:
            return DockerTestResult("infrastructure_error", result.returncode, output)
        if result.returncode == 42 and "INVALID_PATCH:" in output:
            return DockerTestResult("invalid_patch", result.returncode, output)
        # Ohne vollständiges JUnit-XML kein sicherer Vergleich. Das umfasst
        # Collectionfehler, fehlende Testziele und abgebrochene pytest-Läufe.
        junit_path = metadata_path / "junit.xml"
        if not junit_path.is_file():
            return DockerTestResult(
                "infrastructure_error", result.returncode,
                output + "\nINFRA: Kein JUnit-Bericht vorhanden."
            )
        try:
            cases = case_results(junit_path.read_bytes())
        except (OSError, ValueError, ParseError) as exc:
            return DockerTestResult(
                "infrastructure_error", result.returncode,
                output + f"\nINFRA: JUnit-Bericht unvollständig/ungültig: {exc}"
            )

    if result.returncode not in (0, 1):
        return DockerTestResult(
            "infrastructure_error", result.returncode,
            output + f"\nINFRA: pytest Exit-Code {result.returncode} ist nicht auswertbar.", cases,
        )

    raw_status: TestStatus = "failed" if any(c["status"] == "failed" for c in cases.values()) else "passed"
    if baseline_record is None:
        return DockerTestResult(raw_status, result.returncode, output, cases, raw_status)
    try:
        comparison = compare_cases(baseline_record["cases"], cases)
    except (KeyError, TypeError, ValueError) as exc:
        return DockerTestResult("infrastructure_error", result.returncode, f"Baseline-Vergleich nicht möglich: {exc}", cases, raw_status)
    status: TestStatus = "passed" if comparison["no_new_regressions"] else "failed"
    summary = format_comparison(comparison)
    return DockerTestResult(status, result.returncode, output + "\n\n" + summary, cases, raw_status, comparison)
