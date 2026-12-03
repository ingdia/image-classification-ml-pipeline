"""Deploy the app to a Hugging Face Space (Docker SDK, free CPU tier).

Uploads only what the image needs: deploy/huggingface/Dockerfile and README.md become the Space's
Dockerfile and README, plus requirements.txt, src/, scripts/, models/, the committed data files and
the frontend sources (the dashboard is built inside the Space).

Needs a Hugging Face write token (huggingface-cli login, or HF_TOKEN).
Usage:  python scripts/deploy_hf_space.py [space-name]
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_NAME = sys.argv[1] if len(sys.argv) > 1 else "document-classifier"

api = HfApi()
user = api.whoami()["name"]
repo_id = f"{user}/{SPACE_NAME}"
api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

api.upload_file(path_or_fileobj=ROOT / "deploy/huggingface/Dockerfile", path_in_repo="Dockerfile",
                repo_id=repo_id, repo_type="space")
api.upload_file(path_or_fileobj=ROOT / "deploy/huggingface/README.md", path_in_repo="README.md",
                repo_id=repo_id, repo_type="space")
api.upload_folder(
    folder_path=ROOT, repo_id=repo_id, repo_type="space",
    allow_patterns=["requirements.txt", "src/**", "scripts/**", "models/*.h5", "models/*.json",
                    "data/samples/**", "data/dataset_stats.json",
                    "frontend/package.json", "frontend/package-lock.json", "frontend/index.html",
                    "frontend/vite.config.js", "frontend/src/**"],
    ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
    commit_message="Deploy from GitHub repository",
)
print(f"Deployed: https://huggingface.co/spaces/{repo_id}")
print(f"App URL:  https://{user}-{SPACE_NAME}.hf.space".lower())
