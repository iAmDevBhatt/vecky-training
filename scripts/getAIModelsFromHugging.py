from huggingface_hub import login, snapshot_download
import os
from tqdm import tqdm

login("")


base_dir = "E:/AI_Models/HuggingFace"
models = [
    "google/gemma-4-31B-it",
    "WizardLMTeam/WizardCoder-15B-V1.0",
    "tiiuae/falcon-7b",
    "01-ai/Yi-34B"
]

log_file = os.path.join(base_dir, "log.txt")
os.makedirs(base_dir, exist_ok=True)

for idx, model_name in enumerate(models, start=1):
    safe_name = model_name.replace("/", "-")
    target_dir = os.path.join(base_dir, safe_name)

    print(f"[{idx}/{len(models)}] Downloading {model_name} into {target_dir}...")

    try:
        # Wrap each download in tqdm for model-level progress
        with tqdm(total=1, desc=f"{model_name}", unit="model") as pbar:
            snapshot_download(
                repo_id=model_name,
                local_dir=target_dir,
                local_dir_use_symlinks=False
            )
            pbar.update(1)

        print(f"✅ Successfully downloaded {model_name}\n")
    except Exception as e:
        error_msg = f"❌ Failed to download {model_name}: {str(e)}\n"
        print(error_msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(error_msg)
