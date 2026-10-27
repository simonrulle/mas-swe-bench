import sys
import docker
import os
import subprocess
from langchain_core.tools import tool

# Standard-Basisverzeichnis (Fallback)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Aktuelles Arbeits-Repository für die Tools (wird dynamisch angepasst)
CURRENT_REPO_DIR = BASE_DIR

def set_active_repo(repo_path: str):
    """Setzt das aktive Repository für alle Datei- und Test-Tools."""
    global CURRENT_REPO_DIR
    CURRENT_REPO_DIR = os.path.abspath(repo_path)

# Docker Client initialisieren
try:
    docker_client = docker.from_env()
except Exception:
    docker_client = None

def _is_safe_path(file_path: str) -> bool:
    """Prüft, ob der Pfad strikt innerhalb des aktiven Repositories liegt."""
    target_path = os.path.abspath(os.path.join(CURRENT_REPO_DIR, file_path))
    return target_path.startswith(CURRENT_REPO_DIR)

@tool
def read_file(file_path: str) -> str:
    """Liest den Inhalt einer Datei aus dem aktiven Repository."""
    if not _is_safe_path(file_path):
        return "SECURITY ERROR: Zugriff außerhalb des Projektverzeichnisses verweigert!"
        
    full_path = os.path.join(CURRENT_REPO_DIR, file_path) if not os.path.isabs(file_path) else file_path
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Fehler beim Lesen der Datei {file_path}: {str(e)}"

@tool
def write_file(file_path: str, content: str) -> str:
    """Überschreibt eine Datei mit neuem Code oder erstellt sie im aktiven Repository."""
    if not _is_safe_path(file_path):
        return "SECURITY ERROR: Schreiben außerhalb des Projektverzeichnisses verweigert!"
        
    full_path = os.path.join(CURRENT_REPO_DIR, file_path) if not os.path.isabs(file_path) else file_path
    try:
        dirname = os.path.dirname(full_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
            
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Datei {file_path} erfolgreich aktualisiert."
    except Exception as e:
        return f"Fehler beim Schreiben der Datei {file_path}: {str(e)}"

@tool
def run_pytest(test_path: str = "") -> str:
    """Führt pytest im aktiven Repository aus."""
    if test_path and not _is_safe_path(test_path):
        return "SECURITY ERROR: Test-Pfad liegt außerhalb des Projektverzeichnisses!"
        
    try:
        cmd = [sys.executable, "-m", "pytest"]
        if test_path:
            cmd.append(test_path)
            
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=CURRENT_REPO_DIR  # Führt pytest direkt im Repo-Ordner aus!
        )
        
        output = result.stdout + "\n" + result.stderr
        if result.returncode == 0:
            return f"SUCCESS: Alle Tests bestanden!\n\n{output}"
        else:
            return f"FAIL: Tests fehlgeschlagen.\n\n{output}"
            
    except subprocess.TimeoutExpired:
        return "ERROR: Test-Ausführung ist in einen Timeout gelaufen (60s)."
    except Exception as e:
        return f"Fehler bei der Test-Ausführung: {str(e)}"

@tool
def run_pytest_in_docker(instance_id: str, repo_path: str, test_path: str = "") -> str:
    """Führt pytest im isolierten SWE-bench Docker-Container aus."""
    if not docker_client:
        return "ERROR: Docker ist nicht gestartet oder der Docker-Client konnte nicht initialisiert werden."

    image_name = f"swebench/sweb.eval.x86_64.{instance_id}:v1"
    abs_repo_path = os.path.abspath(repo_path)
    
    try:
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