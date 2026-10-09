import json
import time
from datasets import load_dataset
from main import run_architecture
from repo_manager import RepoManager

RESULTS_FILE = "benchmark_results.json"

def run_benchmark(arch_name: str, max_issues: int = 1):
    print("⏳ Lade SWE-bench Lite Datensatz...")
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    repo_mgr = RepoManager()
    
    results = []

    print(f"\n🚀 STARTE BENCHMARK-RUNNER [{arch_name.upper()}] für {max_issues} Issue(s)\n")

    for idx in range(min(max_issues, len(dataset))):
        item = dataset[idx]
        instance_id = item["instance_id"]
        repo_name = item["repo"]
        base_commit = item["base_commit"]
        
        print("\n" + "="*70)
        print(f"📋 ISSUE {idx + 1}/{max_issues}: {instance_id}")
        print("="*70)

        # 1. Repository auf den fehlerhaften Zustand bringen
        try:
            local_repo_path = repo_mgr.prepare_repo(repo_name, base_commit)
        except Exception as e:
            print(f"❌ Fehler beim Repositorium-Setup: {e}")
            continue

        # 2. Input-Daten für das MAS aufbereiten
        issue_data = {
            "issue_description": item["problem_statement"],
            "repo_path": local_repo_path,
            "messages": [],
            "current_patch": "",
            "test_output": "",
            "is_resolved": False,
            "iteration_count": 0
        }

        start_time = time.time()
        
        # 3. Architektur ausführen
        try:
            final_state = run_architecture(arch_name=arch_name, issue_data=issue_data)
            status = "completed"
            patch = repo_mgr.get_patch(local_repo_path)
        except Exception as e:
            print(f"❌ Fehler bei Ausführung: {e}")
            final_state = {}
            status = f"failed: {str(e)}"
            patch = ""

        duration = round(time.time() - start_time, 2)

        # 4. Metriken erfassen
        result_entry = {
            "instance_id": instance_id,
            "architecture": arch_name,
            "status": status,
            "is_resolved": final_state.get("is_resolved", False),
            "iterations": final_state.get("iteration_count", 0),
            "duration_seconds": duration,
            "generated_patch": patch,
            "prompt_tokens": final_state.get("prompt_tokens", 0),
            "completion_tokens": final_state.get("completion_tokens", 0),
            "total_tokens": final_state.get("prompt_tokens", 0) + final_state.get("completion_tokens", 0),
            "total_cost_usd": round(final_state.get("total_cost_usd", 0.0), 4),
            "duration_seconds": duration,
            "generated_patch": patch
        }
        
        results.append(result_entry)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"\n✅ Benchmark-Lauf beendet! Ergebnisse in '{RESULTS_FILE}'.")

if __name__ == "__main__":
    run_benchmark(arch_name="cyclic", max_issues=1)