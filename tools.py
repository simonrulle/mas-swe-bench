import sys
import docker
import os
import subprocess
from langchain_core.tools import tool


# Bestimme das Hauptverzeichnis deines Projekts als absolute Grenze
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Docker Client initialisieren
try:
    docker_client = docker.from_env()
except Exception:
    docker_client = None

def _is_safe_path(file_path: str) -> bool:
    """Prüft, ob der Pfad strikt innerhalb des Projektordners liegt."""
    target_path = os.path.abspath(os.path.join(BASE_DIR, file_path))
    # True nur, wenn der Zielpfad mit dem BASE_DIR beginnt
    return target_path.startswith(BASE_DIR)

@tool
def read_file(file_path: str) -> str:
    """Liest den Inhalt einer Datei aus dem Repository."""
    if not _is_safe_path(file_path):
        return "SECURITY ERROR: Zugriff außerhalb des Projektverzeichnisses verweigert!"
        
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Fehler beim Lesen der Datei {file_path}: {str(e)}"

@tool
def write_file(file_path: str, content: str) -> str:
    """Überschreibt eine Datei mit neuem Code oder erstellt sie."""
    if not _is_safe_path(file_path):
        return "SECURITY ERROR: Schreiben außerhalb des Projektverzeichnisses verweigert!"
        
    try:
        dirname = os.path.dirname(file_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
            
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Datei {file_path} erfolgreich aktualisiert."
    except Exception as e:
        return f"Fehler beim Schreiben der Datei {file_path}: {str(e)}"

@tool
def run_pytest(test_path: str = "") -> str:
    """Führt pytest im lokalen Repository aus."""
    if test_path and not _is_safe_path(test_path):
        return "SECURITY ERROR: Test-Pfad liegt außerhalb des Projektverzeichnisses!"
        
    try:
        # sys.executable nimmt exakt die python.exe aus deiner aktiven venv
        cmd = [sys.executable, "-m", "pytest"]
        if test_path:
            cmd.append(test_path)
            
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=BASE_DIR
        )
        
        output = result.stdout + "\n" + result.stderr
        if result.returncode == 0:
            return f"SUCCESS: Alle Tests bestanden!\n\n{output}"
        else:
            return f"FAIL: Tests fehlgeschlagen.\n\n{output}"
            
    except subprocess.TimeoutExpired:
        return "ERROR: Test-Ausführung ist in einen Timeout gelaufen (30s)."
    except Exception as e:
        return f"Fehler bei der Test-Ausführung: {str(e)}"

@tool
def run_pytest_in_docker(instance_id: str, repo_path: str, test_path: str = "") -> str:
    """
    Führt pytest im isolierten SWE-bench Docker-Container für die jeweilige Instance-ID aus.
    
    Args:
        instance_id: Die SWE-bench ID (z.B. 'astropy__astropy-12907')
        repo_path: Der lokale Pfad zum Repository auf dem Host
        test_path: Optionaler Pfad zu spezifischen Tests
    """
    if not docker_client:
        return "ERROR: Docker ist nicht gestartet oder der Docker-Client konnte nicht initialisiert werden."

    # Image-Name nach SWE-bench Standard
    image_name = f"swebench/sweb.eval.x86_64.{instance_id}:v1"
    
    abs_repo_path = os.path.abspath(repo_path)
    
    try:
        # Container mit ge-mountetem Repository starten und Test ausführen
        container = docker_client.containers.run(
            image=image_name,
            command=f"pytest {test_path}".strip(),
            volumes={
                abs_repo_path: {'bind': '/testbed', 'mode': 'rw'}
            },
            working_dir="/testbed",
            detach=True,
            remove=True
        )
        
        # Output abwarten (mit Timeout)
        result = container.wait(timeout=120)
        logs = container.logs().decode("utf-8")
        
        if result.get("StatusCode") == 0:
            return f"SUCCESS: Alle Tests bestanden!\n\n{logs}"
        else:
            return f"FAIL: Tests fehlgeschlagen.\n\n{logs}"

    except docker.errors.ImageNotFound:
        return f"ERROR: Docker Image '{image_name}' nicht gefunden. Wurde es gepullt?"
    except Exception as e:
        return f"ERROR beim Ausführen im Docker Container: {str(e)}"