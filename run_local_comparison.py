import json
import time
from main import run_architecture

# Der ursprüngliche, fehlerhafte Code (Ausgangszustand)
BROKEN_CALCULATOR_CODE = """def divide(a, b):
    return a / b
"""

# Standard-Testfall für den lokalen Vergleich
DUMMY_ISSUE = {
    "issue_description": "In 'calculator.py' schlägt die Division durch Null fehl. Passe die Funktion so an, dass 0 zurückgegeben wird.",
    "repo_path": "./",
    "messages": [],
    "current_patch": "",
    "test_output": "",
    "is_resolved": False,
    "iteration_count": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_cost_usd": 0.0
}

RESULTS_FILE = "benchmark_results.json"

def reset_calculator_file():
    """Setzt die calculator.py vor jedem Lauf in den fehlerhaften Zustand zurück."""
    with open("calculator.py", "w", encoding="utf-8") as f:
        f.write(BROKEN_CALCULATOR_CODE)
    print("🔄 [Setup] 'calculator.py' wurde auf den fehlerhaften Zustand zurückgesetzt.")

def run_all_architectures():
    architectures = ["sequential", "cyclic", "supervisor"]
    all_results = []

    print("\n" + "="*70)
    print("🚀 STARTE LOKALEN ARCHITEKTUREN-VERGLEICH (MIT AUTO-RESET)")
    print("="*70)

    for arch in architectures:
        print(f"\n--- Führe Architektur aus: {arch.upper()} ---")
        
        # 1. Vor jedem Lauf sicherstellen, dass der Code kaputt ist
        reset_calculator_file()

        # 2. Testfall-Kopie übergeben
        test_data = DUMMY_ISSUE.copy()
        
        start_time = time.time()
        try:
            final_state = run_architecture(arch_name=arch, issue_data=test_data)
            status = "completed"
        except Exception as e:
            print(f"❌ Fehler bei {arch}: {e}")
            final_state = {}
            status = f"failed: {str(e)}"
            
        duration = round(time.time() - start_time, 2)

        # 3. Ergebnis erfassen
        result_entry = {
            "instance_id": "local_calc_division_zero",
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

    # In JSON speichern
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)

    print(f"\n✅ Alle Testläufe beendet! Ergebnisse in '{RESULTS_FILE}' gesichert.")

if __name__ == "__main__":
    run_all_architectures()