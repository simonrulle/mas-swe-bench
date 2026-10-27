import json
import os
import subprocess
import time
from datasets import load_dataset
from main import run_architecture
import tools  # Wichtig: Steuert das aktive Repository für die Tools

RESULTS_FILE = "benchmark_results.json"
PREDICTIONS_FILE = "predictions.jsonl"
WORKSPACE_DIR = "./workspace_repos"

def setup_repository(repo_name, base_commit):
    """Klont das Repository (falls noch nicht geschehen) und checkt den base_commit aus."""
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    
    # Ordnername sicher machen (z. B. "astropy/astropy" -> "astropy__astropy")
    repo_folder_name = repo_name.replace("/", "__")
    target_path = os.path.abspath(os.path.join(WORKSPACE_DIR, repo_folder_name))
    
    if not os.path.exists(target_path):
        print(f"📥 Klone Repository {repo_name} nach {target_path}...")
        clone_cmd = f"git clone https://github.com/{repo_name}.git \"{target_path}\""
        subprocess.run(clone_cmd, shell=True, check=True)
    else:
        print(f"📁 Repository {repo_name} bereits vorhanden. Aktualisiere...")
        subprocess.run(f"git -C \"{target_path}\" fetch origin", shell=True, check=True)
    
    # Auf den exakten base_commit auschecken
    print(f"🔄 Checke base_commit aus: {base_commit}")
    subprocess.run(f"git -C \"{target_path}\" checkout -f {base_commit}", shell=True, check=True)
    
    return target_path

def get_repository_patch(repo_path):
    """Extrahiert den generierten Code-Patch (git diff) aus dem Repository."""
    try:
        result = subprocess.run(
            ["git", "-C", repo_path, "diff"],
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout
    except Exception as e:
        print(f"⚠️ Warnung: Konnte keinen Patch extrahieren: {e}")
        return ""

def run_swebench_benchmark(num_instances=1):
    print(f"\n⏳ Lade SWE-bench Lite Datensatz von Hugging Face...")
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    
    # Nimm die ersten N Instanzen für den Testlauf
    subset = dataset.select(range(num_instances))
    
    # Bestehende Ergebnisse laden (falls vorhanden)
    all_results = []
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            try:
                all_results = json.load(f)
            except json.JSONDecodeError:
                all_results = []

    architectures = ["sequential", "cyclic", "supervisor"]

    print(f"\n🚀 Starte Benchmark auf {num_instances} realen SWE-bench Lite Instanzen...")

    for idx, row in enumerate(subset):
        instance_id = row["instance_id"]
        issue_text = row["problem_statement"]
        repo_name = row["repo"]
        base_commit = row["base_commit"]
        
        print(f"\n" + "="*80)
        print(f"📌 [Issue {idx+1}/{num_instances}] ID: {instance_id}")
        print(f"📦 Repo: {repo_name} | Commit: {base_commit}")
        print("="*80)

        # 1. Repository in den base_commit Zustand bringen
        try:
            repo_path = setup_repository(repo_name, base_commit)
        except Exception as e:
            print(f"❌ Fehler beim Setup des Repositories {repo_name}: {e}")
            continue

        # 2. Dem Tools-Modul das aktive Repo übergeben
        tools.set_active_repo(repo_path)

        for arch in architectures:
            print(f"\n   🔹 Führe Architektur aus: {arch.upper()}...")
            
            # Vor jedem Lauf sicherstellen, dass das Repo im sauberen base_commit ist
            subprocess.run(f"git -C \"{repo_path}\" checkout -f {base_commit}", shell=True, check=True)

            # Initiale Datenstruktur für das Issue
            issue_data = {
                "issue_description": issue_text,
                "repo_path": repo_path,
                "messages": [],
                "current_patch": "",
                "test_output": "",
                "is_resolved": False,
                "iteration_count": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_cost_usd": 0.0
            }

            start_time = time.time()
            try:
                # Agenten-Graph ausführen
                final_state = run_architecture(arch_name=arch, issue_data=issue_data)
                status = "completed"
            except Exception as e:
                print(f"❌ Fehler bei {arch} auf {instance_id}: {e}")
                final_state = {}
                status = f"failed: {str(e)}"
            
            duration = round(time.time() - start_time, 2)

            # 3. Generierten Patch (git diff) aus dem Repo abgreifen
            model_patch = get_repository_patch(repo_path)

            # Ergebnis-Eintrag für unsere ISO/IEC Metriken speichern
            result_entry = {
                "instance_id": instance_id,
                "repo": repo_name,
                "architecture": arch,
                "status": status,
                "is_resolved": final_state.get("is_resolved", False),
                "iterations": final_state.get("iteration_count", 0),
                "prompt_tokens": final_state.get("prompt_tokens", 0),
                "completion_tokens": final_state.get("completion_tokens", 0),
                "total_tokens": final_state.get("prompt_tokens", 0) + final_state.get("completion_tokens", 0),
                "total_cost_usd": round(final_state.get("total_cost_usd", 0.0), 4),
                "duration_seconds": duration
            }
            all_results.append(result_entry)

            # 4. Offizielle SWE-bench Prediction für diesen Lauf in predictions.jsonl schreiben
            prediction_entry = {
                "instance_id": instance_id,
                "model_patch": model_patch,
                "model_name_or_path": f"mas_{arch}"
            }
            with open(PREDICTIONS_FILE, "a", encoding="utf-8") as pf:
                pf.write(json.dumps(prediction_entry) + "\n")

    # JSON-Metriken sichern
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)

    print(f"\n✅ Skalierter Benchmark beendet!")
    print(f"   - Metriken gespeichert in: '{RESULTS_FILE}'")
    print(f"   - SWE-bench Predictions gespeichert in: '{PREDICTIONS_FILE}'")

if __name__ == "__main__":
    run_swebench_benchmark(num_instances=1)