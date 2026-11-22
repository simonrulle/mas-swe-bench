"""Optionale, strikt interne HTTP-Testdienste für reguläre Repository-Tests.

NUR selbst erstellte Reproduktionstests und ursprüngliche Repository-Tests
verwenden diese Umgebung. Der offizielle SWE-bench-Harness bleibt unberührt.

Das Service-Image ist per Digest fixiert. Jeder Test hat ein eigenes internes
Netzwerk ohne externes Gateway und wird auch bei Fehlern aufgeräumt.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import subprocess
import uuid
from typing import Iterator, Mapping

# Digest aus dem vom Nutzer tatsächlich geladenen kennethreitz/httpbin-Image.
# Kein unfixierter :latest-Tag während der Hauptuntersuchung.
HTTPBIN_IMAGE = (
    "kennethreitz/httpbin@sha256:"
    "599fe5e5073102dbb0ee3dbb65f049dab44fa9fc251f6835c9990f8fb196a72b"
)

HTTPBIN_READY_SCRIPT = """python - <<'PY_HTTPBIN_READY'
import socket
import time

for _ in range(50):
    try:
        with socket.create_connection(('mas-httpbin', 80), timeout=1):
            break
    except OSError:
        time.sleep(0.2)
else:
    print('INFRA_HTTPBIN_NOT_READY', flush=True)
    raise SystemExit(70)
PY_HTTPBIN_READY
"""


@dataclass(frozen=True)
class TestServiceOptions:
    docker_args: tuple[str, ...]
    ready_script: str = ""


def _docker(*args: str, timeout: int = 45) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True,
        timeout=timeout, check=False,
    )


@contextmanager
def internal_test_service(config: Mapping[str, str]) -> Iterator[TestServiceOptions]:
    """Erzeugt optional einen isolierten, lokal erreichbaren HTTPBin-Sidecar.

    Kein Docker-Socket wird in einen Agenten- oder Test-Container gemountet.
    Andere Testprofile bleiben vollständig auf ``--network none``.
    """
    service = config.get("service")
    if not service:
        yield TestServiceOptions(("--network", "none"))
        return
    if service != "httpbin":
        raise RuntimeError(f"Unbekannter lokaler Testdienst: {service!r}")

    ident = uuid.uuid4().hex[:12]
    network = f"mas-httptest-{ident}"
    container = f"mas-httpbin-{ident}"
    network_created = False
    container_created = False
    try:
        result = _docker(
            "network", "create", "--driver", "bridge", "--internal",
            "--label", "mas.role=internal-test", network,
        )
        if result.returncode != 0:
            raise RuntimeError("Interne Docker-Netzwerkerstellung fehlgeschlagen: " + result.stderr[-2000:])
        network_created = True

        result = _docker(
            "run", "-d", "--rm", "--name", container,
            "--network", network,
            "--network-alias", "mas-httpbin",
            # Historischer Requests-Test test_auth_is_stripped_on_redirect_off_host:
            # httpbin leitet zu http://www.google.co.uk weiter. Der Alias leitet
            # ausschliesslich innerhalb des abgeschotteten Docker-Netzwerks
            # auf den lokalen HTTPBin-Dienst; die Hostnamen bleiben verschieden.
            "--network-alias", "www.google.co.uk",
            "--memory", "512m", "--cpus", "1", "--pids-limit", "128",
            "--security-opt", "no-new-privileges",
            "--label", "mas.role=internal-httpbin", HTTPBIN_IMAGE,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError("HTTPBin-Testdienst konnte nicht gestartet werden: " + result.stderr[-2000:])
        container_created = True

        # Explizite Proxy-Deaktivierung: nur isolierter Container-DNS-Zugriff.
        yield TestServiceOptions(
            docker_args=(
                "--network", network,
                "--env", "HTTPBIN_URL=http://mas-httpbin/",
                "--env", "HTTP_PROXY=", "--env", "HTTPS_PROXY=",
                "--env", "ALL_PROXY=",
                "--env", "http_proxy=", "--env", "https_proxy=",
                "--env", "all_proxy=",
                "--env", "NO_PROXY=mas-httpbin,localhost,127.0.0.1",
                "--env", "no_proxy=mas-httpbin,localhost,127.0.0.1",
            ),
            ready_script=HTTPBIN_READY_SCRIPT,
        )
    finally:
        if container_created:
            try:
                result = _docker("rm", "-f", container, timeout=30)
                if result.returncode != 0:
                    print("[INFRA-WARNUNG] HTTPBin-Aufräumen fehlgeschlagen:", result.stderr.strip()[-500:])
            except (OSError, subprocess.TimeoutExpired) as exc:
                print("[INFRA-WARNUNG] HTTPBin-Aufräumen fehlgeschlagen:", exc)
        if network_created:
            try:
                result = _docker("network", "rm", network, timeout=30)
                if result.returncode != 0:
                    print("[INFRA-WARNUNG] Testnetzwerk-Aufräumen fehlgeschlagen:", result.stderr.strip()[-500:])
            except (OSError, subprocess.TimeoutExpired) as exc:
                print("[INFRA-WARNUNG] Testnetzwerk-Aufräumen fehlgeschlagen:", exc)
