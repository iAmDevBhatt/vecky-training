import json
import os

RAW_DIR = "data/raw"
OUT_FILE = "data/processed/train.json"

def clean_text(text: str) -> str:
    # Basic cleanup: strip whitespace, normalize newlines
    return text.strip().replace("\n", " ")

def build_dataset():
    samples = []
    for fname in os.listdir(RAW_DIR):
        if fname.endswith(".txt"):
            with open(os.path.join(RAW_DIR, fname), "r", encoding="utf-8") as f:
                content = f.read()
                samples.append({"text": clean_text(content)})

    # Save as JSON lines
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as out:
        for sample in samples:
            out.write(json.dumps(sample) + "\n")

if __name__ == "__main__":
    build_dataset()
    print(f"Dataset saved to {OUT_FILE}")
