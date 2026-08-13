#!/usr/bin/env python3
import sys
import time
import json
import os
import random
import argparse
import shutil
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextStreamer,
    GenerationConfig,
    pipeline
)

HISTORY_FILE = "chat_history.json"
PHRASES_FILE = "phrases.txt"
MAX_TURNS = 8

COLORS = {
    "user": "\033[94m",
    "assistant": "\033[92m",
    "system": "\033[95m",
    "reset": "\033[0m"
}

def spinner(text, delay=0.2, cycles=3):
    for _ in range(cycles):
        for ch in "|/-\\":
            sys.stdout.write(f"\r{text} {ch}")
            sys.stdout.flush()
            time.sleep(delay)
    sys.stdout.write("\r" + " " * (len(text) + 2) + "\r")

def load_phrases():
    if os.path.exists(PHRASES_FILE):
        with open(PHRASES_FILE, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return ["✨ Whirring up response...", "🌀 Pondering existence..."]

def load_history(new_session=False):
    if new_session or not os.path.exists(HISTORY_FILE):
        return [{"role": "system", "content": "You are a witty, whimsical assistant."}]
    with open(HISTORY_FILE, encoding="utf-8") as f:
        return json.load(f)

def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

def get_latest_snapshot(base_dir: str) -> str:
    snapshots_dir = os.path.join(base_dir, "snapshots")
    if not os.path.exists(snapshots_dir):
        raise FileNotFoundError(f"No snapshots folder found in {base_dir}")
    snapshots = [os.path.join(snapshots_dir, d) for d in os.listdir(snapshots_dir)]
    snapshots = [d for d in snapshots if os.path.isdir(d)]
    if not snapshots:
        raise FileNotFoundError(f"No snapshot subfolders found in {snapshots_dir}")
    latest = max(snapshots, key=os.path.getmtime)
    return latest

def resolve_symlinks(snapshot_path: str):
    print(f"{COLORS['system']}🔧 Repairing symlinks in snapshot...{COLORS['reset']}")
    for root, _, files in os.walk(snapshot_path):
        for file in files:
            file_path = os.path.join(root, file)
            if os.path.islink(file_path) or os.path.getsize(file_path) == 0:
                blob_dir = os.path.join(os.path.dirname(snapshot_path), "blobs")
                blob_target = os.path.join(blob_dir, file)
                if os.path.exists(blob_target):
                    shutil.copy2(blob_target, file_path)

def main():
    parser = argparse.ArgumentParser(description="Claude-style HuggingFace CLI (offline)")
    parser.add_argument("--model-base", type=str, default=r"E:\AI_Models\HuggingFace\neuraldaredevil-base",
                        help="Base path to the HuggingFace model (with blobs/refs/snapshots/trees)")
    parser.add_argument("--new-session", action="store_true", help="Start fresh without old memory")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max-length", type=int, default=256, help="Maximum new tokens")
    args = parser.parse_args()

    try:
        model_path = get_latest_snapshot(args.model_base)
        resolve_symlinks(model_path)
    except Exception as e:
        print(f"{COLORS['system']}❌ Could not resolve snapshot: {e}{COLORS['reset']}")
        sys.exit(1)

    print(f"{COLORS['system']}🤖 Booting up model from snapshot: {model_path}{COLORS['reset']}")
    spinner("Thinking...", cycles=4)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        device_str = "GPU" if torch.cuda.is_available() else "CPU"
        print(f"{COLORS['system']}✅ Using device: {device_str}{COLORS['reset']}")
    except Exception as e:
        print(f"{COLORS['system']}❌ Error loading model: {e}{COLORS['reset']}")
        sys.exit(1)

    # Detect if chat_template and generation_config exist
    has_chat_template = hasattr(tokenizer, "apply_chat_template")
    has_gen_config = os.path.exists(os.path.join(model_path, "generation_config.json"))

    mode = "chat_template" if has_chat_template and has_gen_config else "pipeline"
    print(f"{COLORS['system']}⚙️ Mode selected: {mode}{COLORS['reset']}")

    phrases = load_phrases()
    print(f"{COLORS['system']}Welcome to Claude‑style HuggingFace CLI (offline mode)! Type 'exit' to quit.{COLORS['reset']}\n")

    history = load_history(new_session=args.new_session)

    while True:
        prompt = input(f"{COLORS['user']}You > {COLORS['reset']}")
        if prompt.strip().lower() in ["exit", "quit"]:
            print(f"{COLORS['system']}💾 Saving chat history...{COLORS['reset']}")
            save_history(history)
            print(f"{COLORS['system']}👋 Exiting loop. Goodbye!{COLORS['reset']}")
            break

        history.append({"role": "user", "content": prompt})
        if len(history) > MAX_TURNS:
            history = [history[0]] + history[-MAX_TURNS:]

        spinner("Thinking...", cycles=3)
        print(f"{COLORS['system']}{random.choice(phrases)}{COLORS['reset']}\n")

        try:
            if mode == "chat_template":
                try:
                    input_ids = tokenizer.apply_chat_template(history, return_tensors="pt").to(model.device)
                    gen_config = GenerationConfig.from_pretrained(model_path)

                    # override only what you want
                    gen_config.temperature = args.temperature
                    gen_config.max_new_tokens = args.max_length   # ✅ use max_new_tokens, not max_length
                    gen_config.do_sample = True

                    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
                    outputs = model.generate(
                        input_ids,
                        generation_config=gen_config,
                        streamer=streamer
                    )
                    reply = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                except Exception as e:
                    print(f"{COLORS['system']}⚠️ Chat-template failed, falling back to pipeline: {e}{COLORS['reset']}")
                    mode = "pipeline"  # permanently switch
                    chat = pipeline("text-generation", model=model, tokenizer=tokenizer,
                                    device=0 if torch.cuda.is_available() else -1)
                    response = chat(prompt, max_new_tokens=args.max_length,
                                    temperature=args.temperature, do_sample=True,
                                    return_full_text=False)[0]["generated_text"]
                    reply = response[len(prompt):].strip()
            else:
                chat = pipeline("text-generation", model=model, tokenizer=tokenizer,
                                device=0 if torch.cuda.is_available() else -1)
                response = chat(prompt, max_new_tokens=args.max_length,
                                temperature=args.temperature, do_sample=True,
                                return_full_text=False)[0]["generated_text"]
                reply = response[len(prompt):].strip()
        except Exception as e:
            reply = f"⚠️ Error during generation: {e}"


        print(f"\n{COLORS['assistant']}AI > {reply}{COLORS['reset']}\n")

        history.append({"role": "assistant", "content": reply})
        save_history(history)

if __name__ == "__main__":
    main()