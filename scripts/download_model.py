# download_model.py

import sys
import os

# Add scripts directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_PATH, HF_MODEL_REPO

from huggingface_hub import snapshot_download


def check_already_downloaded():
    """
    Check if model already exists.
    """
    config_file = MODEL_PATH / "config.json"
    tokenizer_file = MODEL_PATH / "tokenizer.json"

    return config_file.exists() and tokenizer_file.exists()


print("=" * 60)
print("Downloading Qwen3-4B-Instruct Model")
print("=" * 60)

# Skip if already downloaded
if check_already_downloaded():
    print(f"Model already exists at: {MODEL_PATH}")
    print("Skipping download.")
else:
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    print(f"Repository : {HF_MODEL_REPO}")
    print(f"Save Path  : {MODEL_PATH}")
    print("This may take 10-30 minutes depending on internet speed.")

    snapshot_download(
        repo_id=HF_MODEL_REPO,
        local_dir=str(MODEL_PATH),
        ignore_patterns=[
            "*.gguf",
            "*.bin",
            "*.pt",
            "original/*"
        ],
        resume_download=True,
    )

    print("\nDownload complete!")

print(f"Model saved to: {MODEL_PATH.resolve()}")