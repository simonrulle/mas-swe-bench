import subprocess
from datasets import load_dataset

def pull_top_images(count: int = 3):
    print("⏳ Lade SWE-bench Lite Datensatz zur Abfrage der Docker-Images...")
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    
    for idx in range(count):
        instance_id = dataset[idx]["instance_id"]
        image_name = f"swebench/sweb.eval.x86_64.{instance_id}:v1"
        print(f"\n🐳 Pulle Docker Image {idx+1}/{count}: {image_name}")
        subprocess.run(["docker", "pull", image_name], check=True)

if __name__ == "__main__":
    pull_top_images(count=3)