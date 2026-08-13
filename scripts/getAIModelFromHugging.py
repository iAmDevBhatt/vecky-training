from huggingface_hub import login, snapshot_download

# Authenticate with your Hugging Face token
login("")

# Model and target directory
model_name = "huihui-ai/Qwen3-14B-abliterated"
target_dir = "E:/AI_Models/HuggingFace/Qwen3-14B-abliterated"

# Download all files for the model into target_dir
# Force real files instead of symlinks
snapshot_download(
    repo_id=model_name,
    local_dir=target_dir,
    local_dir_use_symlinks=False
)