import os
import subprocess
import shutil

WORKSPACE_DIR = os.path.abspath("./workspace")

class RepoManager:
    def __init__(self, workspace_dir: str = WORKSPACE_DIR):
        self.workspace_dir = workspace_dir
        os.makedirs(self.workspace_dir, exist_ok=True)

    def prepare_repo(self, repo_name: str, base_commit: str) -> str:
        """
        Klont das Repository falls nicht vorhanden, setzt es auf den base_commit zurück
        und bereinigt nicht nachverfolgte Dateien (git clean).
        """
        folder_name = repo_name.replace("/", "__")
        repo_path = os.path.join(self.workspace_dir, folder_name)

        # 1. Klonen, falls noch nicht lokal gespeichert
        if not os.path.exists(repo_path):
            git_url = f"https://github.com/{repo_name}.git"
            print(f"⏳ Klone Repository {repo_name} nach {repo_path}...")
            subprocess.run(["git", "clone", git_url, repo_path], check=True, capture_output=True)

        # 2. Hard Reset auf den spezifischen Base Commit
        print(f"🔄 Setze Repository auf Base-Commit {base_commit[:8]} zurück...")
        subprocess.run(["git", "checkout", "-f", base_commit], cwd=repo_path, check=True, capture_output=True)
        subprocess.run(["git", "clean", "-fdx"], cwd=repo_path, check=True, capture_output=True)

        return repo_path

    def get_patch(self, repo_path: str) -> str:
        """Extrahiert den vom Agenten generierten Patch via git diff."""
        result = subprocess.run(
            ["git", "diff"], cwd=repo_path, capture_output=True, text=True, check=True
        )
        return result.stdout