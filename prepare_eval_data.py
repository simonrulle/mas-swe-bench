import json
from datasets import load_dataset

def prepare_evaluation_subset():
    print("⏳ Lade SWE-bench Lite Datensatz von Hugging Face...")
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    
    eval_instances = []
    for row in dataset:
        instance_id = row["instance_id"]
        image_name = f"swebench/sweb.eval.x86_64.{instance_id}:v1"
        
        eval_script = row.get("eval_script", "")
        if not eval_script:
            eval_script = "git status\n"
        
        instance_data = {
            "instance_id": instance_id,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "patch": row.get("patch", ""),
            "test_patch": row.get("test_patch", ""),
            "problem_statement": row["problem_statement"],
            "hints_text": row.get("hints_text", ""),
            "created_at": row.get("created_at", ""),
            "version": row.get("version", ""),
            "FAIL_TO_PASS": json.loads(row["FAIL_TO_PASS"]) if isinstance(row.get("FAIL_TO_PASS"), str) else row.get("FAIL_TO_PASS", []),
            "PASS_TO_PASS": json.loads(row["PASS_TO_PASS"]) if isinstance(row.get("PASS_TO_PASS"), str) else row.get("PASS_TO_PASS", []),
            "image": image_name,
            "eval_script": eval_script,
            "log_parser": row.get("log_parser", "pytest"),
            "eval_type": row.get("eval_type", "pytest")  # <--- Hier hinzugefügt
        }
        eval_instances.append(instance_data)
        
    output_filename = "eval_data.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(eval_instances, f, indent=4, ensure_ascii=True)
        
    print(f"✅ {len(eval_instances)} Instanzen erfolgreich in '{output_filename}' vorbereitet!")

if __name__ == "__main__":
    prepare_evaluation_subset()