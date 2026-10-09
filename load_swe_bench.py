from datasets import load_dataset

def inspect_swe_bench():
    print("⏳ Lade SWE-bench Lite Datensatz von Hugging Face...")
    
    # Lädt den offiziellen SWE-bench Lite Split (300 vordefinierte Issues)
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    
    print(f"✅ Datensatz erfolgreich geladen! Anzahl Issues: {len(dataset)}")
    
    # Erstes Beispiel-Issue untersuchen
    sample_issue = dataset[0]
    
    print("\n" + "="*60)
    print("🔍 STRUKTUR EINES SWE-BENCH LITE ISSUES")
    print("="*60)
    print(f"📌 Instance ID:       {sample_issue['instance_id']}")
    print(f"📦 Repository:        {sample_issue['repo']}")
    print(f"🔀 Base Commit:       {sample_issue['base_commit']}")
    print(f"📝 Problem-Desc (Top): {sample_issue['problem_statement'][:300]}...")
    print("="*60 + "\n")
    
    return dataset

if __name__ == "__main__":
    inspect_swe_bench()