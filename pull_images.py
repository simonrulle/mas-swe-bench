from datasets import load_dataset
import subprocess

def pull_top_images(count: int = 5):
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    
    for idx in range(count):
        instance_id = dataset[idx]["instance_id"]
        image_name = f"swebench/sweb.eval.x86_64.{instance_id}:v1"
        print(f"⏳ Pulle Docker Image {idx+1}/{count}: {image_name}...")
        subprocess.run(["docker", "pull", image_name])

if __name__ == "__main__":
    pull_top_images(count=3)